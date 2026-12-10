# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit & parity tests for the in-tree vLLM ManifoldKV backend and ops."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.manifold import (
    LM_DELTA,
    MANIFOLD_PRESETS,
    build_rht_matrix,
    get_lloyd_max_codebook,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_dequant_slots,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    pack_bits,
    slot_size,
    unpack_bits,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def test_registry_and_kv_quant_mode():
    assert set(MANIFOLD_PRESETS.keys()) == {
        "manifold_2b2b",
        "manifold_4b4b",
        "manifold_5b5b_fp16",
    }
    for name in MANIFOLD_PRESETS:
        assert STR_DTYPE_TO_TORCH_DTYPE[name] is torch.uint8
        mode = get_kv_quant_mode(name)
        assert mode.is_manifold
        assert mode != KVQuantMode.NONE
    assert AttentionBackendEnum.MANIFOLD_KV.value.endswith("ManifoldAttentionBackend")
    assert not hasattr(AttentionBackendEnum, "MANIFOLD_MLA")


@pytest.mark.parametrize("bits", [2, 4, 5])
def test_lloyd_max_codebook_bussgang_and_delta(bits: int):
    """Verify each codebook satisfies N(0, 1) Lloyd-Max optimality and LM_DELTA."""
    c, t = get_lloyd_max_codebook(bits, "cpu")
    edges = torch.cat([torch.tensor([-float("inf")]), t, torch.tensor([float("inf")])])
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    probs = 0.5 * (torch.erf(edges[1:] * inv_sqrt2) - torch.erf(edges[:-1] * inv_sqrt2))
    pdfs = torch.exp(-0.5 * edges * edges) / math.sqrt(2.0 * math.pi)
    pdfs = torch.where(torch.isfinite(edges), pdfs, torch.zeros_like(pdfs))
    ez2 = (probs * c * c).sum().item()
    eq_z = (c * (pdfs[:-1] - pdfs[1:])).sum().item()
    mse = 1.0 - ez2
    assert abs(ez2 - eq_z) < 2e-5, f"bits={bits}: Bussgang E[Q^2]={ez2} != E[QZ]={eq_z}"
    assert abs(mse - LM_DELTA[bits]) < 2e-5, (
        f"bits={bits}: MSE={mse} != LM_DELTA={LM_DELTA[bits]}"
    )


def test_rht_orthonormality_and_dc_spreading():
    dev = _device()
    for d in (64, 128, 256):
        R = build_rht_matrix(d, dev)
        eye = torch.eye(d, device=dev, dtype=torch.float32)
        assert (R @ R.T - eye).abs().max().item() < 1e-5
        assert (R.T @ R - eye).abs().max().item() < 1e-5
        ones = torch.ones((1, d), device=dev, dtype=torch.float32)
        rot = ones @ R
        assert rot.abs().max().item() < 0.5 * math.sqrt(d)


@pytest.mark.parametrize("bits", [2, 4, 5])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_bit_pack_unpack_roundtrip(bits: int, head_dim: int):
    dev = _device()
    torch.manual_seed(bits * 100 + head_dim)
    codes = torch.randint(0, 1 << bits, (4, 8, head_dim), device=dev, dtype=torch.long)
    packed = pack_bits(codes, bits)
    assert packed.shape == (4, 8, (head_dim * bits) // 8)
    unpacked = unpack_bits(packed, bits, head_dim)
    assert torch.equal(codes, unpacked)


@pytest.mark.parametrize(
    "preset_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_triton_vs_pytorch_store_parity_and_padding_slots(
    preset_name: str, head_dim: int
):
    """Fused Triton store must match CPU reference and preserve -1 padding slots."""
    dev = _device()
    torch.manual_seed(17)
    preset = get_manifold_preset(preset_name)
    N, Hk, block_size = 24, 4, 16
    ss = slot_size(head_dim, preset, block_size=block_size)
    R = build_rht_matrix(head_dim, dev)

    k = torch.randn((N, Hk, head_dim), device=dev, dtype=torch.float16) * 2.0
    v = torch.randn((N, Hk, head_dim), device=dev, dtype=torch.float16) * 2.0
    slots = torch.arange(N, device=dev, dtype=torch.int64)
    slots[3] = -1
    slots[11] = -1

    cache_triton = torch.full(
        (2, block_size, Hk, ss), 0xA5, device=dev, dtype=torch.uint8
    )
    cache_cpu = torch.full(
        (2, block_size, Hk, ss), 0xA5, device="cpu", dtype=torch.uint8
    )

    manifold_store(k, v, cache_triton, slots, R, preset)
    manifold_store(k.cpu(), v.cpu(), cache_cpu, slots.cpu(), R.cpu(), preset)

    # Padding slots (-1) must remain untouched in planar k_codes/v_codes/k_sc/v_sc
    from vllm.v1.attention.ops.manifold import dc_subblock_size, subblock_layout

    sub_blk = dc_subblock_size(block_size)
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    k_pack = (head_dim * preset.k_bits) // 8
    kv_sub_t = cache_triton.view(-1, Hk, sub_blk * ss)
    for bad_slot in (3, 11):
        ps, ot = bad_slot // sub_blk, bad_slot % sub_blk
        assert (
            kv_sub_t[
                ps,
                :,
                layout["k_codes"][0] + ot * k_pack : layout["k_codes"][0]
                + (ot + 1) * k_pack,
            ]
            == 0xA5
        ).all()

    valid = torch.tensor(
        [i for i in range(N) if i not in (3, 11)], device=dev, dtype=torch.long
    )
    k_t, v_t = manifold_dequant_slots(
        cache_triton, valid, head_dim, R, preset, out_dtype=torch.float32
    )
    k_r, v_r = manifold_dequant_slots(
        cache_cpu.to(dev), valid, head_dim, R, preset, out_dtype=torch.float32
    )
    assert (k_t - k_r).abs().max().item() < 2e-2, f"{preset_name} K store mismatch"
    assert (v_t - v_r).abs().max().item() < 2e-2, f"{preset_name} V store mismatch"


@pytest.mark.parametrize(
    "preset_name,head_dim",
    [
        ("manifold_2b2b", 64),
        ("manifold_2b2b", 128),
        ("manifold_2b2b", 256),
        ("manifold_4b4b", 64),
        ("manifold_4b4b", 128),
        ("manifold_4b4b", 256),
        ("manifold_5b5b_fp16", 64),
        ("manifold_5b5b_fp16", 128),
        ("manifold_5b5b_fp16", 256),
    ],
)
def test_store_dequant_and_paged_decode_parity_and_exact_error(
    preset_name: str, head_dim: int
):
    """Verify fused paged decode matches dequant SDPA AND stays bounded vs unquantized
    K/V."""
    dev = _device()
    torch.manual_seed(42)
    preset = get_manifold_preset(preset_name)
    B, Hq, Hk = 2, 8, 2
    block_size = 16
    seq_lens = torch.tensor([37, 25], device=dev, dtype=torch.int32)
    num_blocks = 12
    ss = slot_size(head_dim, preset, block_size=block_size)
    kv_cache = torch.zeros(
        (num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8
    )
    R = build_rht_matrix(head_dim, dev)

    block_table = torch.tensor(
        [[2, 5, 0, 9], [1, 7, 3, 4]], device=dev, dtype=torch.int32
    )
    k_raw_list, v_raw_list = [], []
    for b in range(B):
        L = int(seq_lens[b].item())
        k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        k_raw_list.append(k)
        v_raw_list.append(v)
        slots = [
            int(block_table[b, pos // block_size].item()) * block_size
            + (pos % block_size)
            for pos in range(L)
        ]
        manifold_store(
            k,
            v,
            kv_cache,
            torch.tensor(slots, device=dev, dtype=torch.int64),
            R,
            preset,
        )

    query = torch.randn((B, Hq, head_dim), device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(head_dim)
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5

    out_fused = manifold_paged_decode_attention(
        query, kv_cache, block_table, seq_lens, R, preset, scale, sinks=sinks
    )

    ks, vs = manifold_dequant_kv(
        kv_cache, block_table, seq_lens, head_dim, R, preset, out_dtype=torch.float32
    )
    g = Hq // Hk
    for b in range(B):
        kh = ks[b].transpose(0, 1).repeat_interleave(g, dim=0)
        vh = vs[b].transpose(0, 1).repeat_interleave(g, dim=0)
        logits = (
            torch.bmm(query[b].float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1)
            * scale
        )
        probs = torch.softmax(torch.cat([logits, sinks.view(Hq, 1)], dim=-1), dim=-1)[
            :, :-1
        ]
        ref_b = torch.bmm(probs.unsqueeze(1), vh).squeeze(1).to(query.dtype)
        max_diff = (out_fused[b].float() - ref_b.float()).abs().max().item()
        assert max_diff < 2e-2, f"{preset_name} D={head_dim} max_diff={max_diff}"

        kh_exact = k_raw_list[b].float().transpose(0, 1).repeat_interleave(g, dim=0)
        vh_exact = v_raw_list[b].float().transpose(0, 1).repeat_interleave(g, dim=0)
        logits_ex = (
            torch.bmm(query[b].float().unsqueeze(1), kh_exact.transpose(1, 2)).squeeze(
                1
            )
            * scale
        )
        probs_ex = torch.softmax(
            torch.cat([logits_ex, sinks.view(Hq, 1)], dim=-1), dim=-1
        )[:, :-1]
        exact_b = torch.bmm(probs_ex.unsqueeze(1), vh_exact).squeeze(1)
        rel_err = (out_fused[b].float() - exact_b).pow(2).mean().item() / exact_b.pow(
            2
        ).mean().item()
        max_rel = (
            0.015 if preset.k_bits == 5 else (0.04 if preset.k_bits == 4 else 0.32)
        )
        assert rel_err < max_rel, f"{preset_name} D={head_dim} exact rel_err={rel_err}"


@pytest.mark.parametrize(
    "sliding_window,use_sinks", [(None, False), (16, False), (None, True), (16, True)]
)
def test_streaming_prefill_mixed_continuation_swa_sinks(
    sliding_window: int | None, use_sinks: bool
):
    """Verify P0-1 mixed prefill + P0-3 streaming tiled attention with SWA and sinks."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    dev = _device()
    torch.manual_seed(99)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    sinks = (
        torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5 if use_sinks else None
    )
    impl = ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=1.0 / math.sqrt(D),
        num_kv_heads=Hk,
        sliding_window=sliding_window,
        kv_cache_dtype="manifold_5b5b_fp16",
        sinks=sinks,
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    ss = slot_size(D, "manifold_5b5b_fp16", block_size=block_size)
    kv_cache = torch.zeros((6, block_size, Hk, ss), device=dev, dtype=torch.uint8)

    # Req 1 has 24 cached prefix tokens across blocks 2 & 3 (slots 32..55)
    k_prefix = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    v_prefix = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_prefix,
        v_prefix,
        kv_cache,
        torch.arange(32, 56, device=dev, dtype=torch.int64),
        layer,
    )

    # Req 0: 32 first-chunk tokens (blocks 0 & 1); Req 1: 8 continuation tokens (slots
    # 56..63)
    q0 = torch.randn((32, Hq, D), device=dev, dtype=torch.float16)
    k0 = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    v0 = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    q1 = torch.randn((8, Hq, D), device=dev, dtype=torch.float16)
    k1 = torch.randn((8, Hk, D), device=dev, dtype=torch.float16)
    v1 = torch.randn((8, Hk, D), device=dev, dtype=torch.float16)

    q_all = torch.cat([q0, q1], dim=0)
    k_all = torch.cat([k0, k1], dim=0)
    v_all = torch.cat([v0, v1], dim=0)
    cur_slots = torch.cat(
        [
            torch.arange(0, 32, device=dev, dtype=torch.int64),
            torch.arange(56, 64, device=dev, dtype=torch.int64),
        ]
    )
    impl._store_kv(k_all, v_all, kv_cache, cur_slots, layer)

    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 32, 40], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 32, 40], dtype=torch.int32),
        seq_lens=torch.tensor([32, 32], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([32, 32], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        max_query_len=32,
        max_seq_len=32,
    )

    out = impl._prefill_attention(
        q_all,
        k_all,
        v_all,
        kv_cache,
        meta,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer,
    )

    k1_full = (
        torch.cat([k_prefix, k1], dim=0)
        .float()
        .transpose(0, 1)
        .repeat_interleave(Hq // Hk, dim=0)
    )
    v1_full = (
        torch.cat([v_prefix, v1], dim=0)
        .float()
        .transpose(0, 1)
        .repeat_interleave(Hq // Hk, dim=0)
    )
    logits = torch.bmm(q1.float().transpose(0, 1), k1_full.transpose(1, 2)) * impl.scale
    q_pos = torch.arange(24, 32, device=dev)[:, None]
    k_pos = torch.arange(32, device=dev)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & (k_pos >= (q_pos - sliding_window + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        probs = torch.softmax(
            torch.cat([logits, sinks.view(Hq, 1, 1).expand(Hq, 8, 1)], dim=-1), dim=-1
        )[..., :-1]
    else:
        probs = torch.softmax(logits, dim=-1)
    ref1 = torch.bmm(probs, v1_full).transpose(0, 1)
    rel_err = (out[32:40].float() - ref1).pow(2).mean().item() / ref1.pow(
        2
    ).mean().item()
    assert rel_err < 0.02, f"sw={sliding_window} sinks={use_sinks} rel_err={rel_err}"

    # Also assert Req 0 (first-chunk 32 tokens, unquantized K/V)
    k0_h = k0.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    v0_h = v0.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits0 = torch.bmm(q0.float().transpose(0, 1), k0_h.transpose(1, 2)) * impl.scale
    pos0 = torch.arange(32, device=dev)
    mask0 = pos0[None, :] <= pos0[:, None]
    if sliding_window is not None:
        mask0 = mask0 & (pos0[None, :] >= (pos0[:, None] - sliding_window + 1))
    logits0 = logits0.masked_fill(~mask0.unsqueeze(0), float("-inf"))
    if sinks is not None:
        probs0 = torch.softmax(
            torch.cat([logits0, sinks.view(Hq, 1, 1).expand(Hq, 32, 1)], dim=-1), dim=-1
        )[..., :-1]
    else:
        probs0 = torch.softmax(logits0, dim=-1)
    ref0 = torch.bmm(probs0, v0_h).transpose(0, 1)
    assert (out[0:32].float() - ref0).abs().max().item() < 2.5e-2


def test_unsupported_features_raise():
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionBackend,
        ManifoldAttentionImpl,
    )

    assert ManifoldAttentionBackend.supports_head_size(128)
    assert ManifoldAttentionBackend.supports_head_size(256)
    assert not ManifoldAttentionBackend.supports_head_size(192)

    with pytest.raises(NotImplementedError):
        ManifoldAttentionImpl(8, 128, 0.1, logits_soft_cap=30.0)
    with pytest.raises(NotImplementedError):
        ManifoldAttentionImpl(8, 128, 0.1, alibi_slopes=[0.1] * 8)
    with pytest.raises(ValueError):
        ManifoldAttentionImpl(8, 192, 0.1)


def test_customize_spec_page_size():
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionBackend

    for name in MANIFOLD_PRESETS:
        spec = AttentionSpec(
            block_size=64,
            num_kv_heads=4,
            head_size=256,
            dtype=torch.uint8,
            kv_quant_mode=get_kv_quant_mode(name),
        )
        cust = ManifoldAttentionBackend.customize_spec(spec)
        assert cust.state_content_bytes == slot_size(256, name, block_size=64)
        if name == "manifold_2b2b":
            assert cust.state_content_bytes == 148
        if name == "manifold_4b4b":
            assert cust.state_content_bytes == 276
        if name == "manifold_5b5b_fp16":
            assert cust.state_content_bytes == 340


@pytest.mark.parametrize(
    "preset_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_paged_verify_attention_mtp(preset_name: str, head_dim: int):
    """Verify multi-token verify/MTP paged attention matches dequantized causal SDPA."""
    dev = _device()
    torch.manual_seed(123)
    preset = get_manifold_preset(preset_name)
    B, q_len, Hq, Hk = 2, 5, 8, 2
    block_size = 16
    seq_lens = torch.tensor([41, 29], device=dev, dtype=torch.int32)
    num_blocks = 12
    ss = slot_size(head_dim, preset, block_size=block_size)
    kv_cache = torch.zeros(
        (num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8
    )
    R = build_rht_matrix(head_dim, dev)
    block_table = torch.tensor(
        [[2, 5, 0, 9], [1, 7, 3, 4]], device=dev, dtype=torch.int32
    )

    for b in range(B):
        L = int(seq_lens[b].item())
        k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.float16)
        slots = [
            int(block_table[b, pos // block_size].item()) * block_size
            + (pos % block_size)
            for pos in range(L)
        ]
        manifold_store(
            k,
            v,
            kv_cache,
            torch.tensor(slots, device=dev, dtype=torch.int64),
            R,
            preset,
        )

    query = torch.randn((B, q_len, Hq, head_dim), device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(head_dim)
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5
    ks, vs = manifold_dequant_kv(
        kv_cache, block_table, seq_lens, head_dim, R, preset, out_dtype=torch.float32
    )
    g = Hq // Hk
    for b in range(B):
        L = int(seq_lens[b].item())
        out_fused_b = manifold_paged_verify_attention(
            query[b], kv_cache, block_table[b], L, R, preset, scale, sinks=sinks
        )
        kh = ks[b].transpose(0, 1).repeat_interleave(g, dim=0)
        vh = vs[b].transpose(0, 1).repeat_interleave(g, dim=0)
        logits = torch.bmm(query[b].float().transpose(0, 1), kh.transpose(1, 2)) * scale
        q_pos = torch.arange(L - q_len, L, device=dev)[:, None]
        k_pos = torch.arange(L, device=dev)[None, :]
        mask = k_pos <= q_pos
        logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(
            torch.cat([logits, sinks.view(Hq, 1, 1).expand(Hq, q_len, 1)], dim=-1),
            dim=-1,
        )[..., :-1]
        ref_b = torch.bmm(probs, vh).transpose(0, 1).to(query.dtype)
        max_diff = (out_fused_b.float() - ref_b.float()).abs().max().item()
        assert max_diff < 2.5e-2, (
            f"verify {preset_name} D={head_dim} max_diff={max_diff}"
        )


@pytest.mark.parametrize(
    "preset_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
@pytest.mark.parametrize("sliding_window", [None, 256])
def test_streaming_prefill_multi_tile_long_context(
    preset_name: str, sliding_window: int | None
):
    """Verify multi-tile (>2048 cached tokens) streaming continuation prefill and SWA
    tile skip."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    dev = _device()
    torch.manual_seed(77)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    cached_len, cont_len = 2304, 16  # 144 blocks -> verify kernel on GPU (q_len=16)
    total_len = cached_len + cont_len
    n_blks = (total_len + block_size - 1) // block_size
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5
    impl = ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=1.0 / math.sqrt(D),
        num_kv_heads=Hk,
        sliding_window=sliding_window,
        kv_cache_dtype=preset_name,
        sinks=sinks,
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    ss = slot_size(D, preset_name, block_size=block_size)
    kv_cache = torch.zeros((n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)

    k_all = torch.randn((total_len, Hk, D), device=dev, dtype=torch.float16)
    v_all = torch.randn((total_len, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_all,
        v_all,
        kv_cache,
        torch.arange(total_len, device=dev, dtype=torch.int64),
        layer,
    )

    q_cont = torch.randn((cont_len, Hq, D), device=dev, dtype=torch.float16)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, cont_len], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, cont_len], dtype=torch.int32),
        seq_lens=torch.tensor([total_len], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([total_len], dtype=torch.int32),
        block_table=torch.arange(n_blks, device=dev, dtype=torch.int32).unsqueeze(0),
        max_query_len=cont_len,
        max_seq_len=total_len,
    )

    out = impl._prefill_attention(
        q_cont,
        k_all[cached_len:],
        v_all[cached_len:],
        kv_cache,
        meta,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer,
    )

    # Compare against dequantized KV reference so we verify exact multi-tile
    # accumulation
    ks, vs = manifold_dequant_kv(
        kv_cache,
        meta.block_table,
        meta.seq_lens,
        D,
        layer._tq_Pi,
        get_manifold_preset(preset_name),
        out_dtype=torch.float32,
    )
    kh = ks[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q_cont.float().transpose(0, 1), kh.transpose(1, 2)) * impl.scale
    q_pos = torch.arange(cached_len, total_len, device=dev)[:, None]
    k_pos = torch.arange(total_len, device=dev)[None, :]
    mask = k_pos <= q_pos
    if sliding_window is not None:
        mask = mask & (k_pos >= (q_pos - sliding_window + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(
        torch.cat([logits, sinks.view(Hq, 1, 1).expand(Hq, cont_len, 1)], dim=-1),
        dim=-1,
    )[..., :-1]
    ref = torch.bmm(probs, vh).transpose(0, 1)
    max_diff = (out.float() - ref).abs().max().item()
    assert max_diff < 2.5e-2, (
        f"multi-tile {preset_name} sw={sliding_window} max_diff={max_diff}"
    )


@pytest.mark.parametrize(
    "preset_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
def test_streaming_multi_tile_online_softmax_rescaling(preset_name: str):
    """Exercise >= 4 KV tiles in _streaming_tiled_attention directly (cross-tile
    rescaling + SWA skip)."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    dev = _device()
    torch.manual_seed(314)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    cached_len, q_len = 288, 24
    total_len = (
        cached_len + q_len
    )  # 312 tokens (SWA=96 exercises 2 KV tiles at kv_chunk_tokens=64)
    n_blks = (total_len + block_size - 1) // block_size
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5
    sw = 96
    impl = ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=1.0 / math.sqrt(D),
        num_kv_heads=Hk,
        sliding_window=sw,
        kv_cache_dtype=preset_name,
        sinks=sinks,
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    kv_cache = torch.zeros(
        (n_blks, block_size, Hk, slot_size(D, preset_name, block_size=block_size)),
        device=dev,
        dtype=torch.uint8,
    )
    k_all = torch.randn((total_len, Hk, D), device=dev, dtype=torch.float16)
    v_all = torch.randn((total_len, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_all,
        v_all,
        kv_cache,
        torch.arange(total_len, device=dev, dtype=torch.int64),
        layer,
    )
    q = torch.randn((q_len, Hq, D), device=dev, dtype=torch.float16)
    bt_row = torch.arange(n_blks, device=dev, dtype=torch.int32)

    out = impl._streaming_tiled_attention(
        qr=q.float(),
        kv_len=total_len,
        q_len=q_len,
        k_source=None,
        v_source=None,
        kv_cache=kv_cache,
        block_table_row=bt_row,
        R=layer._tq_Pi,
        kv_chunk_tokens=64,
        q_chunk_tokens=8,
    )
    ks, vs = manifold_dequant_kv(
        kv_cache,
        bt_row.unsqueeze(0),
        torch.tensor([total_len], device=dev, dtype=torch.int32),
        D,
        layer._tq_Pi,
        get_manifold_preset(preset_name),
        out_dtype=torch.float32,
    )
    kh = ks[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q.float().transpose(0, 1), kh.transpose(1, 2)) * impl.scale
    q_pos = torch.arange(cached_len, total_len, device=dev)[:, None]
    k_pos = torch.arange(total_len, device=dev)[None, :]
    mask = (k_pos <= q_pos) & (k_pos >= (q_pos - sw + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(
        torch.cat([logits, sinks.view(Hq, 1, 1).expand(Hq, q_len, 1)], dim=-1), dim=-1
    )[..., :-1]
    ref = torch.bmm(probs, vh).transpose(0, 1)
    assert (out.float() - ref).abs().max().item() < 1e-2


def test_decode_swa_with_null_blocks():
    """Verify q_len=1 decode with sliding_window ignores pre-window null blocks."""
    dev = _device()
    torch.manual_seed(271)
    preset = get_manifold_preset("manifold_5b5b_fp16")
    Hq, Hk, D, block_size = 8, 2, 128, 16
    L, sw = 48, 16
    kv_cache = torch.zeros(
        (6, block_size, Hk, slot_size(D, preset, block_size=block_size)),
        device=dev,
        dtype=torch.uint8,
    )
    # Put garbage in block 0 (null block) and valid data in blocks 2 & 3 (positions
    # 16..47)
    kv_cache[0].fill_(0xFF)
    R = build_rht_matrix(D, dev)
    k = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    v = torch.randn((32, Hk, D), device=dev, dtype=torch.float16)
    slots = torch.cat(
        [torch.arange(32, 48, device=dev), torch.arange(48, 64, device=dev)]
    ).long()
    manifold_store(k, v, kv_cache, slots, R, preset)

    block_table = torch.tensor([[0, 2, 3]], device=dev, dtype=torch.int32)
    seq_lens = torch.tensor([L], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.float16)
    scale = 1.0 / math.sqrt(D)
    out = manifold_paged_decode_attention(
        q, kv_cache, block_table, seq_lens, R, preset, scale, sliding_window=sw
    )

    ks, vs = manifold_dequant_kv(
        kv_cache,
        torch.tensor([[2, 3]], device=dev, dtype=torch.int32),
        torch.tensor([32], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
    )
    kh = ks[0][16:].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0][16:].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q[0].float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1) * scale
    probs = torch.softmax(logits, dim=-1)
    ref = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
    assert (out[0].float() - ref).abs().max().item() < 2e-2


def test_async_spec_verify_uses_device_seq_len_and_piecewise_cg():
    """K1/K2 regression: optimistic seq_lens_cpu must not corrupt verify; spec uses
    PIECEWISE CG."""
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionImpl,
        ManifoldAttentionMetadataBuilder,
    )

    # K1 check: builder drops to UNIFORM_SINGLE_TOKEN_DECODE when speculative_config is
    # set
    assert (
        ManifoldAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=None), None
        )
        == AttentionCGSupport.UNIFORM_BATCH
    )
    assert (
        ManifoldAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=object()), None
        )
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    comp_cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    cg_mode = comp_cfg.resolve_cudagraph_mode_and_sizes(
        min_cg_support=AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
        min_cg_attn_backend="MANIFOLD_KV",
        uniform_decode_query_len=5,
        piecewise_capture_available=True,
    )
    assert not cg_mode.has_full_cudagraphs()

    dev = _device()
    torch.manual_seed(55)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    true_len, q_len, rejected = 41, 5, 3
    impl = ManifoldAttentionImpl(
        Hq, D, 1.0 / math.sqrt(D), Hk, kv_cache_dtype="manifold_5b5b_fp16"
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    kv_cache = torch.zeros(
        (6, block_size, Hk, slot_size(D, "manifold_5b5b_fp16", block_size=block_size)),
        device=dev,
        dtype=torch.uint8,
    )
    k_all = torch.randn((true_len + rejected, Hk, D), device=dev, dtype=torch.float16)
    v_all = torch.randn((true_len + rejected, Hk, D), device=dev, dtype=torch.float16)
    # Write true_len tokens + stale rejected tokens beyond true_len
    impl._store_kv(
        k_all,
        v_all,
        kv_cache,
        torch.arange(true_len + rejected, device=dev, dtype=torch.int64),
        layer,
    )
    q = torch.randn((q_len, Hq, D), device=dev, dtype=torch.float16)

    # Async spec decode: host seq_lens_cpu is optimistic (true_len + rejected), device
    # seq_lens is exact (true_len)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, q_len], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, q_len], dtype=torch.int32),
        seq_lens=torch.tensor([true_len], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([true_len + rejected], dtype=torch.int32),
        block_table=torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32),
        max_query_len=q_len,
        max_seq_len=true_len + rejected,
    )
    out = impl._prefill_attention(
        q,
        k_all[true_len - q_len : true_len],
        v_all[true_len - q_len : true_len],
        kv_cache,
        meta,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer,
    )
    ks, vs = manifold_dequant_kv(
        kv_cache,
        meta.block_table,
        meta.seq_lens,
        D,
        layer._tq_Pi,
        get_manifold_preset("manifold_5b5b_fp16"),
        out_dtype=torch.float32,
    )
    kh = ks[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q.float().transpose(0, 1), kh.transpose(1, 2)) * impl.scale
    q_pos = torch.arange(true_len - q_len, true_len, device=dev)[:, None]
    k_pos = torch.arange(true_len, device=dev)[None, :]
    logits = logits.masked_fill(~(k_pos <= q_pos).unsqueeze(0), float("-inf"))
    ref = torch.bmm(torch.softmax(logits, dim=-1), vh).transpose(0, 1)
    assert (out.float() - ref).abs().max().item() < 2.5e-2


@pytest.mark.parametrize("head_dim", [128, 256])
def test_continuation_prefill_large_q_scratch_fa_or_streaming(
    head_dim: int, monkeypatch: pytest.MonkeyPatch
):
    """Exercise q_len >= 17 continuation prefill (scratch-FA on XPU/SM80+, streaming on
    SM75)."""
    import vllm.v1.attention.backends.manifold_attn as ma_mod
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    called = {"unpack": 0}
    orig_unpack = ma_mod.manifold_unpack_paged_to_bf16

    def _spy_unpack(*args, **kwargs):
        called["unpack"] += 1
        return orig_unpack(*args, **kwargs)

    monkeypatch.setattr(ma_mod, "manifold_unpack_paged_to_bf16", _spy_unpack)

    dev = _device()
    torch.manual_seed(88)
    Hq, Hk, block_size = 8, 2, 16
    cached_len, q_len = 64, 24
    total_len = cached_len + q_len
    n_blks = (total_len + block_size - 1) // block_size
    impl = ManifoldAttentionImpl(
        Hq, head_dim, 1.0 / math.sqrt(head_dim), Hk, kv_cache_dtype="manifold_5b5b_fp16"
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    kv_cache = torch.zeros(
        (
            n_blks,
            block_size,
            Hk,
            slot_size(head_dim, "manifold_5b5b_fp16", block_size=block_size),
        ),
        device=dev,
        dtype=torch.uint8,
    )
    k_all = torch.randn((total_len, Hk, head_dim), device=dev, dtype=torch.float16)
    v_all = torch.randn((total_len, Hk, head_dim), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_all,
        v_all,
        kv_cache,
        torch.arange(total_len, device=dev, dtype=torch.int64),
        layer,
    )
    q = torch.randn((q_len, Hq, head_dim), device=dev, dtype=torch.float16)
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, q_len], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, q_len], dtype=torch.int32),
        seq_lens=torch.tensor([total_len], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([total_len], dtype=torch.int32),
        block_table=torch.arange(n_blks, device=dev, dtype=torch.int32).unsqueeze(0),
        max_query_len=q_len,
        max_seq_len=total_len,
    )
    impl._prefill_attention(
        q,
        k_all[cached_len:],
        v_all[cached_len:],
        kv_cache,
        meta,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer,
    )
    if impl.fa_version is not None:
        assert called["unpack"] == 1, (
            "Expected scratch-FA manifold_unpack_paged_to_bf16 path"
        )


def test_mixed_decode_and_prefill_forward():
    """Exercise ManifoldAttentionImpl.forward() with a mixed batch (1 decode + 1
    continuation prefill)."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantMetadata

    dev = _device()
    torch.manual_seed(101)
    Hq, Hk, D, block_size = 8, 2, 128, 16
    impl = ManifoldAttentionImpl(
        Hq, D, 1.0 / math.sqrt(D), Hk, kv_cache_dtype="manifold_5b5b_fp16"
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev)
    ss = slot_size(D, "manifold_5b5b_fp16", block_size=block_size)
    kv_cache = torch.zeros((8, block_size, Hk, ss), device=dev, dtype=torch.uint8)

    # Req 0 (decode): 20 cached tokens in blocks [0, 1]; new token at slot 20
    # Req 1 (prefill continuation): 24 cached tokens in blocks [2, 3]; 4 new tokens at
    # slots 56..59
    k_dec_prev = torch.randn((20, Hk, D), device=dev, dtype=torch.float16)
    v_dec_prev = torch.randn((20, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_dec_prev,
        v_dec_prev,
        kv_cache,
        torch.arange(20, device=dev, dtype=torch.int64),
        layer,
    )

    k_pre_prev = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    v_pre_prev = torch.randn((24, Hk, D), device=dev, dtype=torch.float16)
    impl._store_kv(
        k_pre_prev,
        v_pre_prev,
        kv_cache,
        torch.arange(32, 56, device=dev, dtype=torch.int64),
        layer,
    )

    q_all = torch.randn((5, Hq, D), device=dev, dtype=torch.float16)
    k_all = torch.randn((5, Hk, D), device=dev, dtype=torch.float16)
    v_all = torch.randn((5, Hk, D), device=dev, dtype=torch.float16)
    slot_mapping = torch.tensor([20, 56, 57, 58, 59], device=dev, dtype=torch.int64)
    meta = TurboQuantMetadata(
        seq_lens=torch.tensor([21, 28], device=dev, dtype=torch.int32),
        slot_mapping=slot_mapping,
        block_table=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5,
        max_query_len=4,
        max_seq_len=28,
        is_prefill=True,
        num_decodes=1,
        num_decode_tokens=1,
        query_start_loc_cpu=torch.tensor([0, 1, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([21, 28], dtype=torch.int32),
    )
    kv_cache_vllm = kv_cache.transpose(1, 2)
    impl.do_kv_cache_update(layer, k_all, v_all, kv_cache_vllm, slot_mapping)
    out = impl.forward(layer, q_all, k_all, v_all, kv_cache_vllm, meta)
    assert out.shape == (5, Hq * D)
    out = out.view(5, Hq, D)
    assert torch.isfinite(out).all()

    ks, vs = manifold_dequant_kv(
        kv_cache,
        meta.block_table,
        meta.seq_lens,
        D,
        layer._tq_Pi,
        get_manifold_preset("manifold_5b5b_fp16"),
        out_dtype=torch.float32,
    )
    # Check decode req 0
    kh0 = ks[0][:21].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh0 = vs[0][:21].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    ref0 = torch.bmm(
        torch.softmax(
            torch.bmm(q_all[0:1].float().transpose(0, 1), kh0.transpose(1, 2))
            * impl.scale,
            dim=-1,
        ),
        vh0,
    ).transpose(0, 1)
    assert (out[0:1].float() - ref0).abs().max().item() < 2.5e-2
    # Check prefill req 1
    kh1 = ks[1][:28].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh1 = vs[1][:28].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits1 = (
        torch.bmm(q_all[1:5].float().transpose(0, 1), kh1.transpose(1, 2)) * impl.scale
    )
    q_pos = torch.arange(24, 28, device=dev)[:, None]
    k_pos = torch.arange(28, device=dev)[None, :]
    logits1 = logits1.masked_fill(~(k_pos <= q_pos).unsqueeze(0), float("-inf"))
    ref1 = torch.bmm(torch.softmax(logits1, dim=-1), vh1).transpose(0, 1)
    assert (out[1:5].float() - ref1).abs().max().item() < 2.5e-2


def test_v2_dc_mean_and_sign_bit_gate_parity():
    """Verify planar FP8 rotated DC mean + 0-byte sign-bit gate g_t on non-zero DC
    blocks +
    needle token."""
    from vllm.v1.attention.ops.manifold import (
        dc_subblock_size,
        subblock_layout,
        unpack_scale_gate_u16,
    )

    dev = _device()
    torch.manual_seed(2026)
    preset = get_manifold_preset("manifold_2b2b")
    Hq, Hk, D, block_size = 8, 2, 128, 64
    L = 128  # 2 full 64-token DC sub-blocks
    ss = slot_size(D, preset, block_size=block_size)
    kv_cache = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, dev)

    # Strong block DC mean (+3.0 on K, -2.5 on V) + a needle token at pos 10 pointing
    # opposite (-4.0)
    k = torch.randn((L, Hk, D), device=dev, dtype=torch.float16) * 0.5 + 3.0
    v = torch.randn((L, Hk, D), device=dev, dtype=torch.float16) * 0.5 - 2.5
    k[10] = -4.0  # ||k[10] - mu||^2 > ||k[10]||^2 -> gate g_k[10] MUST be 0!
    v[10] = +4.0  # gate g_v[10] MUST be 0!
    slots = torch.arange(L, device=dev, dtype=torch.int64)
    manifold_store(k, v, kv_cache, slots, R, preset)

    # Verify sign-bit gate packed in bit 15: normal tokens g=1, needle token pos 10 g=0
    sub_blk = dc_subblock_size(block_size)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    kv_sub = kv_cache.view(2, Hk, sub_blk * ss)
    ksc_u16 = (
        kv_sub[0, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(Hk, sub_blk)
    )
    _, g_k = unpack_scale_gate_u16(ksc_u16)
    assert g_k[:, 10].sum().item() == 0.0, (
        "Needle token must opt out of DC centering (g_t=0)"
    )
    assert g_k[:, 20].mean().item() == 1.0, (
        "Typical DC-aligned token must opt in (g_t=1)"
    )

    # Verify fused Triton decode matches exact dequantized FP32 reference
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.float16)
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([L], device=dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(D)
    out = manifold_paged_decode_attention(q, kv_cache, bt, sl, R, preset, scale)
    ks, vs = manifold_dequant_kv(
        kv_cache, bt, sl, D, R, preset, out_dtype=torch.float32
    )
    kh = ks[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    ref = torch.bmm(
        torch.softmax(
            torch.bmm(q[0].float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1) * scale,
            dim=-1,
        ).unsqueeze(1),
        vh,
    ).squeeze(1)
    assert (out[0].float() - ref).abs().max().item() < 2e-2

    # Verify DC-centered MSE is dramatically lower than uncentered energy
    rel_k_err = (ks[0] - k.float()).pow(2).mean().item() / k.float().pow(
        2
    ).mean().item()
    assert rel_k_err < 0.03, (
        f"DC-centered 2-bit K relative MSE should be tiny (<0.03), got {rel_k_err}"
    )


def test_v2_postrope_cs_preconditioning_and_exact_sinks():
    """Verify 0-byte post-RoPE Cauchy-Schwarz preconditioning (R_k, R_q) and exact BF16
    sinks 0..3."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl

    dev = _device()
    torch.manual_seed(777)
    Hq, Hk, D, block_size = 8, 2, 128, 64
    L = 128
    # Strongly anisotropic QK-norm weights (50x outlier channels + near-dead channels)
    kw = torch.ones(D, device=dev, dtype=torch.float32)
    qw = torch.ones(D, device=dev, dtype=torch.float32)
    kw[:8] = 50.0
    kw[64:72] = 50.0
    qw[:8] = 0.2
    qw[64:72] = 0.2
    kw[16:32] = 1e-4
    kw[80:96] = 1e-4

    impl = ManifoldAttentionImpl(
        Hq, D, 1.0 / math.sqrt(D), Hk, kv_cache_dtype="manifold_2b2b"
    )
    layer = SimpleNamespace(_mkv_qk_norm=(kw, qw, D))
    impl._ensure_on_device(layer, dev)

    # Check exact inner-product identity: R_q @ R_k^T = I on active channels
    prod = layer._mkv_R_q @ layer._mkv_R_k.T
    active = kw > 1e-3
    assert (
        prod[active][:, active] - torch.eye(int(active.sum()), device=dev)
    ).abs().max().item() < 1e-4

    ss = slot_size(D, "manifold_2b2b", block_size=block_size)
    kv_cache = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    # Build post-RoPE keys reflecting anisotropic k_norm gains + massive sink at pos 0
    k = (
        torch.randn((L, Hk, D), device=dev, dtype=torch.float32) * kw.view(1, 1, D)
    ).to(torch.bfloat16)
    v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
    k[0] = k[0] * 10.0  # massive sink at position 0!
    v[0] = v[0] * 5.0

    impl._store_kv(
        k, v, kv_cache, torch.arange(L, device=dev, dtype=torch.int64), layer
    )
    impl._save_exact_sinks_batch(layer, [(0, 4, 0)], k, v, num_blocks=2)

    q = (
        torch.randn((1, Hq, D), device=dev, dtype=torch.float32) * qw.view(1, 1, D)
    ).to(torch.bfloat16)
    meta = SimpleNamespace(
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        seq_lens=torch.tensor([L], device=dev, dtype=torch.int32),
        max_seq_len=L,
    )
    out_fused = impl._decode_attention(
        q, kv_cache, meta, layer._tq_Pi, layer._tq_centroids, layer._tq_PiT, layer
    )
    # Exact BF16 sink parity check against manifold_dequant_kv (rotated_space=True)
    ks, vs = manifold_dequant_kv(
        kv_cache,
        meta.block_table,
        meta.seq_lens,
        D,
        layer._tq_PiT,
        impl.preset,
        out_dtype=torch.float32,
        sink_k=layer._mkv_sink_k,
        sink_v=layer._mkv_sink_v,
        blk_to_sink=layer._mkv_blk_to_sink,
        rotated_space=True,
    )
    kh = ks[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = vs[0].transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    qb = torch.matmul(q[0].float(), layer._mkv_R_q).unsqueeze(1)
    ref_rot = torch.bmm(
        torch.softmax(
            torch.bmm(qb, kh.transpose(1, 2)).squeeze(1) * impl.scale, dim=-1
        ).unsqueeze(1),
        vh,
    ).squeeze(1)
    ref = torch.matmul(ref_rot, layer._tq_PiT.T.contiguous())
    assert (out_fused[0].float() - ref).abs().max().item() < 2.5e-2


def _exact_decode_ref(
    q_row: torch.Tensor,  # (Hq, D)
    k_seq: torch.Tensor,  # (L, Hk, D)
    v_seq: torch.Tensor,  # (L, Hk, D)
    scale: float,
) -> torch.Tensor:
    Hq, Hk = q_row.shape[0], k_seq.shape[1]
    kh = k_seq.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = v_seq.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = (
        torch.bmm(q_row.float().unsqueeze(1), kh.transpose(1, 2)).squeeze(1) * scale
    )
    return torch.bmm(torch.softmax(logits, dim=-1).unsqueeze(1), vh).squeeze(1)


@pytest.mark.parametrize(
    "dtype_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
@pytest.mark.parametrize("D", [128, 256])
def test_v2_decode_tail_ring_and_online_dc_flush(dtype_name: str, D: int):
    """Verify 1-token-at-a-time decode across 64/128 boundaries with BlockPool BF16
    tail + online DC flush."""
    from vllm.v1.attention.ops.manifold import (
        manifold_tail_update_and_flush,
        subblock_layout,
    )
    from vllm.v1.attention.ops.manifold.tail_ring import compute_bp_tail_layout

    dev = _device()
    torch.manual_seed(1337)
    preset = get_manifold_preset(dtype_name)
    Hq, Hk, block_size = 8, 2, 64
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, _ = compute_bp_tail_layout(block_size, ss, D)
    num_blocks = 5 + k_tail
    kv_cache = torch.zeros(
        (num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8
    )
    R = build_rht_matrix(D, dev)
    scale = 1.0 / math.sqrt(D)

    sink_k = torch.zeros((8, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    sink_v = torch.zeros((8, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    b2s = torch.full((num_blocks,), -1, device=dev, dtype=torch.int32)
    b2s[1] = 0

    total_L = 140
    k_all = (
        torch.randn((total_L, Hk, D), device=dev, dtype=torch.float32) * 0.4 + 4.0
    ).to(torch.bfloat16)
    v_all = (
        torch.randn((total_L, Hk, D), device=dev, dtype=torch.float32) * 0.4 - 3.0
    ).to(torch.bfloat16)
    k_all[0] *= 8.0
    v_all[0] *= 4.0

    # Block 0 = null_block, data blocks = [1, 2, 3], tail blocks = [5 .. 5+k_tail)
    bt = torch.tensor([[1, 2, 3, 4]], device=dev, dtype=torch.int32)
    tbt = torch.arange(5, 5 + k_tail, device=dev, dtype=torch.int32).unsqueeze(0)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)

    for step in range(total_L):
        seq_len = step + 1
        sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
        manifold_tail_update_and_flush(
            key=k_all[step : step + 1],
            value=v_all[step : step + 1],
            kv_cache=kv_cache,
            block_table=bt,
            seq_lens=sl,
            R_v=R,
            R_k=R,
            preset=preset,
            tail_blk_table=tbt,
            blk_to_sink=b2s,
            sink_k=sink_k,
            sink_v=sink_v,
        )

        if seq_len in (3, 25, 64, 100, 128, 140):
            out = manifold_paged_decode_attention(
                q,
                kv_cache,
                bt,
                sl,
                R,
                preset,
                scale,
                exact_sink_k=sink_k,
                exact_sink_v=sink_v,
                blk_to_sink=b2s,
                tail_blk_table=tbt,
            )
            if seq_len < 64:
                ref = _exact_decode_ref(q[0], k_all[:seq_len], v_all[:seq_len], scale)
            else:
                if seq_len in (64, 128):
                    layout = subblock_layout(D, preset, sub_blk=64)
                    blk_id = int(bt[0, (seq_len - 1) // block_size].item())
                    kv_sub = kv_cache.view(num_blocks, Hk, 64 * ss)
                    assert (
                        kv_sub[blk_id, :, layout["k_mu"][0] : layout["k_mu"][1]]
                        .abs()
                        .sum()
                        .item()
                        > 0
                    )
                    assert (
                        kv_sub[blk_id, :, layout["v_mu"][0] : layout["v_mu"][1]]
                        .abs()
                        .sum()
                        .item()
                        > 0
                    )
                ks, vs = manifold_dequant_kv(
                    kv_cache,
                    bt,
                    sl,
                    D,
                    R,
                    preset,
                    out_dtype=torch.float32,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    blk_to_sink=b2s,
                    rotated_space=True,
                )
                ks0, vs0 = ks[0].clone(), vs[0].clone()
                q_end = (seq_len // 64) * 64
                if q_end < seq_len:
                    ks0[q_end:seq_len] = torch.matmul(k_all[q_end:seq_len].float(), R)
                    vs0[q_end:seq_len] = torch.matmul(v_all[q_end:seq_len].float(), R)
                ref_rot = _exact_decode_ref(
                    torch.matmul(q[0].float(), R), ks0, vs0, scale
                )
                ref = torch.matmul(ref_rot, R.T.contiguous())
            err = (out[0].float() - ref).abs().max().item()
            rel = err / max(1.0, ref.abs().max().item())
            assert rel < 1.5e-2, f"seq_len={seq_len} mismatch: err={err} rel={rel}"


def test_v2_tail_flush_bitwidth_monotonicity():
    """Online 64-token DC tail flush satisfies MSE(5b) < 0.35*MSE(4b) < 0.15*MSE(2b)."""
    from vllm.v1.attention.ops.manifold import manifold_tail_update_and_flush
    from vllm.v1.attention.ops.manifold.tail_ring import compute_bp_tail_layout

    dev = _device()
    torch.manual_seed(42)
    Hk, D, block_size = 4, 128, 64
    k = (torch.randn((64, Hk, D), device=dev, dtype=torch.float32) + 1.5).to(
        torch.bfloat16
    )
    v = (torch.randn((64, Hk, D), device=dev, dtype=torch.float32) - 0.8).to(
        torch.bfloat16
    )
    R = build_rht_matrix(D, dev)
    bt = torch.tensor([[1]], device=dev, dtype=torch.int32)
    sl64 = torch.tensor([64], device=dev, dtype=torch.int32)

    mses = {}
    for name in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
        preset = get_manifold_preset(name)
        ss = slot_size(D, preset, block_size=block_size)
        k_tail, _ = compute_bp_tail_layout(block_size, ss, D)
        kv = torch.zeros(
            (2 + k_tail, block_size, Hk, ss), device=dev, dtype=torch.uint8
        )
        tbt = torch.arange(2, 2 + k_tail, device=dev, dtype=torch.int32).unsqueeze(0)
        for t in range(64):
            manifold_tail_update_and_flush(
                k[t : t + 1],
                v[t : t + 1],
                kv,
                bt,
                torch.tensor([t + 1], device=dev, dtype=torch.int32),
                R,
                R,
                preset,
                tail_blk_table=tbt,
            )
        ks, vs = manifold_dequant_kv(
            kv, bt, sl64, D, R, preset, out_dtype=torch.float32
        )
        mses[name] = (
            (ks[0] - k.float()).pow(2).mean().item(),
            (vs[0] - v.float()).pow(2).mean().item(),
        )
    assert mses["manifold_5b5b_fp16"][0] < 0.35 * mses["manifold_4b4b"][0], mses
    assert mses["manifold_5b5b_fp16"][1] < 0.35 * mses["manifold_4b4b"][1], mses
    assert mses["manifold_4b4b"][0] < 0.15 * mses["manifold_2b2b"][0], mses


def test_v2_customize_spec_extra_blocks_and_hybrid_auto(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify customize_spec sets extra_blocks_per_req and auto hybrid Value scaling."""
    import types

    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionBackend
    from vllm.v1.attention.ops.manifold.format import attach_manifold_qk_norm_weights
    from vllm.v1.kv_cache_interface import AttentionSpec

    for dtype_name, mode, expected_tail in (
        ("manifold_2b2b", KVQuantMode.MANIFOLD_2B2B, 8),
        ("manifold_4b4b", KVQuantMode.MANIFOLD_4B4B, 4),
        ("manifold_5b5b_fp16", KVQuantMode.MANIFOLD_5B5B_FP16, 4),
    ):
        spec = AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.uint8,
            kv_quant_mode=mode,
        )
        cust = ManifoldAttentionBackend.customize_spec(spec)
        assert cust.state_content_bytes == slot_size(128, dtype_name, block_size=64)
        assert cust.extra_blocks_per_req == expected_tail

    small_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.MANIFOLD_2B2B,
    )
    assert ManifoldAttentionBackend.customize_spec(small_spec).extra_blocks_per_req == 0

    monkeypatch.delenv("VLLM_MANIFOLD_VALUE_SCALE", raising=False)
    assert (
        get_manifold_preset("manifold_2b2b", is_hybrid=False).v_use_proj_exact is False
    )
    assert get_manifold_preset("manifold_2b2b", is_hybrid=True).v_use_proj_exact is True

    class _DummyAttn(torch.nn.Module):
        head_size = 64

    class _DummyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _DummyAttn()
            self.k_norm = torch.nn.LayerNorm(64)
            self.q_norm = torch.nn.LayerNorm(64)

    class _DummyHybrid(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                layer_types=["linear_attention", "full_attention"]
            )
            self.block = _DummyBlock()

    m = _DummyHybrid()
    assert attach_manifold_qk_norm_weights(m) == 1
    assert getattr(m.block.attn, "_mkv_is_hybrid", False) is True


@pytest.mark.parametrize(
    "mode", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
def test_v2_blockpool_backed_tail_parity(mode: str):
    """Non-contiguous BlockPool tail blocks must round-trip slices losslessly, match
    exact BF16 attention on partial tails, and match `manifold_store` on flush."""
    from vllm.v1.attention.ops.manifold.tail_ring import (
        bp_tail_read_slice,
        bp_tail_write_slice,
        compute_bp_tail_layout,
        manifold_tail_update_and_flush,
    )

    dev = _device()
    torch.manual_seed(2029)
    B, Hq, Hk, D, block_size = 2, 8, 2, 128, 64
    preset = get_manifold_preset(mode)
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    assert 1 <= k_tail <= 8 and toks_per_blk >= 8

    num_blocks = 4 + B * k_tail
    kv_bp = torch.zeros((num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([[1], [2]], device=dev, dtype=torch.int32)
    tbt = torch.tensor(
        [[3 + b + i * B for i in range(k_tail)] for b in range(B)],
        device=dev,
        dtype=torch.int32,
    )
    R = build_rht_matrix(D, dev)
    scale = 1.0 / math.sqrt(D)

    k_chk = torch.randn((23, Hk, D), device=dev, dtype=torch.bfloat16)
    v_chk = torch.randn((23, Hk, D), device=dev, dtype=torch.bfloat16)
    bp_tail_write_slice(kv_bp, tbt[0], 0, k_chk, v_chk, toks_per_blk)
    k_rd, v_rd = torch.empty_like(k_chk), torch.empty_like(v_chk)
    assert bp_tail_read_slice(kv_bp, tbt[0], 0, 23, k_rd, v_rd, toks_per_blk)
    assert torch.equal(k_rd, k_chk) and torch.equal(v_rd, v_chk)
    kv_bp.zero_()

    k_all = torch.randn((64, B, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5 + 1.5
    v_all = torch.randn((64, B, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5 - 1.0
    q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)

    for step in range(64):
        sl = torch.full((B,), step + 1, device=dev, dtype=torch.int32)
        manifold_tail_update_and_flush(
            k_all[step],
            v_all[step],
            kv_bp,
            bt,
            sl,
            R,
            R,
            preset,
            tail_blk_table=tbt,
        )
        if step == 36:
            out_bp = manifold_paged_decode_attention(
                q, kv_bp, bt, sl, R, preset, scale, max_seq_len=37, tail_blk_table=tbt
            )
            for b in range(B):
                ref = _exact_decode_ref(q[b], k_all[:37, b], v_all[:37, b], scale)
                rel = (out_bp[b].float() - ref).abs().max().item() / max(
                    1.0, ref.abs().max().item()
                )
                assert rel < 1.5e-2, f"{mode} b={b} partial-tail rel={rel}"

    # Verify flushed 64-token blocks match manifold_store with sink_token_mask=[0..3]
    kv_ref = torch.zeros_like(kv_bp)
    sink_mask = torch.zeros(64, device=dev, dtype=torch.bool)
    sink_mask[:4] = True
    for b in range(B):
        blk = int(bt[b, 0].item())
        slots = torch.arange(blk * 64, (blk + 1) * 64, device=dev, dtype=torch.int64)
        manifold_store(
            k_all[:, b],
            v_all[:, b],
            kv_ref,
            slots,
            R,
            preset,
            sink_token_mask=sink_mask,
        )
    ks_bp, vs_bp = manifold_dequant_kv(
        kv_bp, bt, torch.full((B,), 64, device=dev, dtype=torch.int32), D, R, preset
    )
    ks_ref, vs_ref = manifold_dequant_kv(
        kv_ref, bt, torch.full((B,), 64, device=dev, dtype=torch.int32), D, R, preset
    )
    for b in range(B):
        cos_k = torch.nn.functional.cosine_similarity(
            ks_bp[b].float().flatten().unsqueeze(0),
            ks_ref[b].float().flatten().unsqueeze(0),
        ).item()
        cos_v = torch.nn.functional.cosine_similarity(
            vs_bp[b].float().flatten().unsqueeze(0),
            vs_ref[b].float().flatten().unsqueeze(0),
        ).item()
        assert cos_k > 0.999 and cos_v > 0.999, f"{mode} flush cos=({cos_k}, {cos_v})"


@pytest.mark.parametrize(
    "mode", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
def test_v2_hybrid_value_proj_scale_parity(mode: str, monkeypatch: pytest.MonkeyPatch):
    """Verify VLLM_MANIFOLD_VALUE_SCALE=proj_exact matches CPU reference in both
    manifold_store and BlockPool tail flush."""
    from vllm.v1.attention.ops.manifold.tail_ring import (
        compute_bp_tail_layout,
        manifold_tail_update_and_flush,
    )

    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", "proj_exact")
    preset = get_manifold_preset(mode)
    assert preset.v_use_proj_exact is True and preset.v_unbiased is True

    dev = _device()
    torch.manual_seed(2031)
    Hk, D, block_size = 2, 128, 64
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, _ = compute_bp_tail_layout(block_size, ss, D)
    R = build_rht_matrix(D, dev)
    k = torch.randn((block_size, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
    v = torch.randn((block_size, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8

    slots = torch.arange(block_size, 2 * block_size, device=dev, dtype=torch.int64)
    kv_tri = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    kv_cpu = torch.zeros((2, block_size, Hk, ss), dtype=torch.uint8)
    manifold_store(k, v, kv_tri, slots, R, preset)
    manifold_store(k.cpu(), v.cpu(), kv_cpu, slots.cpu(), R.cpu(), preset)
    bt = torch.tensor([[1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([block_size], device=dev, dtype=torch.int32)
    _, vs_t = manifold_dequant_kv(kv_tri, bt, sl, D, R, preset, out_dtype=torch.float32)
    _, vs_c = manifold_dequant_kv(
        kv_cpu, bt.cpu(), sl.cpu(), D, R.cpu(), preset, out_dtype=torch.float32
    )
    diff = (vs_t[0].cpu() - vs_c[0]).abs()
    assert diff.mean().item() < 5e-3
    assert (
        torch.nn.functional.cosine_similarity(
            vs_t[0].cpu().flatten().unsqueeze(0), vs_c[0].flatten().unsqueeze(0)
        ).item()
        > 0.9999
    )

    kv_bp = torch.zeros((2 + k_tail, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    tbt = torch.arange(2, 2 + k_tail, device=dev, dtype=torch.int32).unsqueeze(0)
    for t in range(block_size):
        manifold_tail_update_and_flush(
            k[t : t + 1],
            v[t : t + 1],
            kv_bp,
            bt,
            torch.tensor([t + 1], device=dev, dtype=torch.int32),
            R,
            R,
            preset,
            tail_blk_table=tbt,
        )
    _, vs_bp = manifold_dequant_kv(kv_bp, bt, sl, D, R, preset, out_dtype=torch.float32)
    assert (vs_bp[0][4:] - v[4:].float()).pow(2).mean().item() < (
        0.15 if preset.v_bits == 2 else 0.015
    )


def test_v2_hybrid_large_block_size_bp_tail_parity():
    """Verify BlockPool-backed tails on hybrid large blocks (block_size=512, D=256)."""
    from vllm.v1.attention.ops.manifold.tail_ring import (
        compute_bp_tail_layout,
        manifold_tail_update_and_flush,
    )

    dev = _device()
    torch.manual_seed(2032)
    B, Hq, Hk, D, block_size = 2, 8, 2, 256, 512
    preset = get_manifold_preset("manifold_2b2b")
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, D)
    assert k_tail == 1 and toks_per_blk >= 64

    kv_bp = torch.zeros((6, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([[1], [2]], device=dev, dtype=torch.int32)
    tbt = torch.tensor([[4], [5]], device=dev, dtype=torch.int32)
    R = build_rht_matrix(D, dev)
    scale = 1.0 / math.sqrt(D)
    q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
    k_seq = torch.randn((B, 64, Hk, D), device=dev, dtype=torch.bfloat16) + 1.2
    v_seq = torch.randn((B, 64, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5

    for step in range(64):
        sl = torch.full((B,), step + 1, device=dev, dtype=torch.int32)
        manifold_tail_update_and_flush(
            k_seq[:, step],
            v_seq[:, step],
            kv_bp,
            bt,
            sl,
            R,
            R,
            preset,
            tail_blk_table=tbt,
        )
        if step == 40:
            out_bp = manifold_paged_decode_attention(
                q, kv_bp, bt, sl, R, preset, scale, max_seq_len=41, tail_blk_table=tbt
            )
            for b in range(B):
                ref = _exact_decode_ref(q[b], k_seq[b, :41], v_seq[b, :41], scale)
                rel = (out_bp[b].float() - ref).abs().max().item() / max(
                    1.0, ref.abs().max().item()
                )
                assert rel < 1.5e-2

    ks, vs = manifold_dequant_kv(
        kv_bp, bt, torch.full((B,), 64, device=dev, dtype=torch.int32), D, R, preset
    )
    for b in range(B):
        assert (ks[b][4:].float() - k_seq[b, 4:].float()).pow(2).mean().item() < 0.2
        assert (vs[b][4:].float() - v_seq[b, 4:].float()).pow(2).mean().item() < 0.2


def test_v2_prefix_cache_sink_and_bp_tail_isolation():
    """Two requests sharing prefix-cached Block 1 preserve exact BF16 sinks 0..3
    without clobbering while keeping completely isolated BlockPool tail blocks."""
    from vllm.v1.attention.ops.manifold.tail_ring import (
        compute_bp_tail_layout,
        manifold_tail_update_and_flush,
    )

    dev = _device()
    torch.manual_seed(2033)
    Hq, Hk, D, block_size = 8, 2, 128, 64
    preset = get_manifold_preset("manifold_2b2b")
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, _ = compute_bp_tail_layout(block_size, ss, D)
    R = build_rht_matrix(D, dev)
    scale = 1.0 / math.sqrt(D)

    num_blocks = 4 + 2 * k_tail
    kv = torch.zeros((num_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    k_pref = torch.randn((block_size, Hk, D), device=dev, dtype=torch.bfloat16)
    v_pref = torch.randn((block_size, Hk, D), device=dev, dtype=torch.bfloat16)
    k_pref[0] *= 20.0
    v_pref[0] *= 5.0
    slots_pref = torch.arange(block_size, 2 * block_size, device=dev, dtype=torch.int64)
    manifold_store(k_pref, v_pref, kv, slots_pref, R, preset)

    sink_k = torch.zeros((4, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    sink_v = torch.zeros((4, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    sink_k[0] = (k_pref[:4].float() @ R).to(torch.bfloat16)
    sink_v[0] = (v_pref[:4].float() @ R).to(torch.bfloat16)
    b2s = torch.full((num_blocks,), -1, device=dev, dtype=torch.int32)
    b2s[1] = 0

    bt = torch.tensor([[1, 2], [1, 3]], device=dev, dtype=torch.int32)
    tbt = torch.tensor(
        [list(range(4, 4 + k_tail)), list(range(4 + k_tail, 4 + 2 * k_tail))],
        device=dev,
        dtype=torch.int32,
    )
    k_suf = torch.randn((2, 20, Hk, D), device=dev, dtype=torch.bfloat16)
    v_suf = torch.randn((2, 20, Hk, D), device=dev, dtype=torch.bfloat16)
    v_suf[0] += 4.0
    v_suf[1] -= 4.0

    for t in range(20):
        sl = torch.full((2,), block_size + t + 1, device=dev, dtype=torch.int32)
        manifold_tail_update_and_flush(
            k_suf[:, t],
            v_suf[:, t],
            kv,
            bt,
            sl,
            R,
            R,
            preset,
            tail_blk_table=tbt,
        )

    q = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16)
    sl_final = torch.full((2,), block_size + 20, device=dev, dtype=torch.int32)
    out_batched = manifold_paged_decode_attention(
        q,
        kv,
        bt,
        sl_final,
        R,
        preset,
        scale,
        max_seq_len=block_size + 20,
        exact_sink_k=sink_k,
        exact_sink_v=sink_v,
        blk_to_sink=b2s,
        tail_blk_table=tbt,
    )
    for r in range(2):
        out_single = manifold_paged_decode_attention(
            q[r : r + 1],
            kv,
            bt[r : r + 1],
            sl_final[r : r + 1],
            R,
            preset,
            scale,
            max_seq_len=block_size + 20,
            exact_sink_k=sink_k,
            exact_sink_v=sink_v,
            blk_to_sink=b2s,
            tail_blk_table=tbt[r : r + 1],
        )
        assert (out_batched[r] - out_single[0]).abs().max().item() < 1e-3
    assert (out_batched[0].float() - out_batched[1].float()).abs().mean().item() > 0.25
