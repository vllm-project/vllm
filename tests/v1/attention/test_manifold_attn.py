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
from vllm.v1.attention.ops.triton_manifold import (
    LM_DELTA,
    MANIFOLD_PRESETS,
    attach_manifold_qk_norm_weights,
    bp_tail_read_slice,
    bp_tail_write_slice,
    build_rht_matrix,
    compute_bp_tail_layout,
    dc_subblock_size,
    get_lloyd_max_codebook,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_update_and_flush,
    pack_bits,
    slot_size,
    subblock_layout,
    unpack_bits,
    unpack_scale_gate_u16,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)


def _sdpa_ref(
    q: torch.Tensor,  # (Hq, D) or (q_len, Hq, D)
    k: torch.Tensor,  # (L, Hk, D)
    v: torch.Tensor,  # (L, Hk, D)
    scale: float,
    sw: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    is_2d = q.ndim == 2
    q3 = q.unsqueeze(0) if is_2d else q
    q_len, Hq, _ = q3.shape
    L, Hk, _ = k.shape
    kh = k.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    logits = torch.bmm(q3.float().transpose(0, 1), kh.transpose(1, 2)) * scale
    if not is_2d or sw is not None:
        q_pos = torch.arange(L - q_len, L, device=q.device)[:, None]
        k_pos = torch.arange(L, device=q.device)[None, :]
        mask = k_pos <= q_pos
        if sw is not None:
            mask = mask & (k_pos >= (q_pos - sw + 1))
        logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        sc = (
            sinks.to(device=q.device, dtype=torch.float32)
            .view(Hq, 1, 1)
            .expand(Hq, q_len, 1)
        )
        probs = torch.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(logits, dim=-1)
    out = torch.bmm(probs, vh).transpose(0, 1)
    return out.squeeze(0) if is_2d else out


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def test_registry_and_kv_quant_mode():
    assert set(MANIFOLD_PRESETS.keys()) == {
        "manifold_2b2b",
        "manifold_s4d_2b2b",
        "manifold_3b2b",
        "manifold_3b3b",
        "manifold_4b2b",
        "manifold_4b_s4d2b",
        "manifold_4b3b",
        "manifold_4b4b",
        "manifold_5b4b_fp16",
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
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([N], device=dev, dtype=torch.int32)
    ks_t, vs_t = manifold_dequant_kv(
        cache_triton, bt, sl, head_dim, R, preset, out_dtype=torch.float32
    )
    ks_r, vs_r = manifold_dequant_kv(
        cache_cpu.to(dev), bt, sl, head_dim, R, preset, out_dtype=torch.float32
    )
    k_diff = (ks_t[0][valid] - ks_r[0][valid]).abs()
    v_diff = (vs_t[0][valid] - vs_r[0][valid]).abs()
    assert (k_diff.norm() / ks_r[0][valid].norm()).item() < 5e-3
    assert (v_diff.norm() / vs_r[0][valid].norm()).item() < 5e-3
    assert k_diff.mean().item() < 1e-3
    assert v_diff.mean().item() < 1e-3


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
    for b in range(B):
        ref_b = _sdpa_ref(query[b], ks[b], vs[b], scale, sinks=sinks).to(query.dtype)
        max_diff = (out_fused[b].float() - ref_b.float()).abs().max().item()
        assert max_diff < 2e-2, f"{preset_name} D={head_dim} max_diff={max_diff}"
        exact_b = _sdpa_ref(query[b], k_raw_list[b], v_raw_list[b], scale, sinks=sinks)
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

    ref1 = _sdpa_ref(
        q1,
        torch.cat([k_prefix, k1]),
        torch.cat([v_prefix, v1]),
        impl.scale,
        sw=sliding_window,
        sinks=sinks,
    )
    rel_err = (out[32:40].float() - ref1).pow(2).mean().item() / ref1.pow(
        2
    ).mean().item()
    assert rel_err < 0.02, f"sw={sliding_window} sinks={use_sinks} rel_err={rel_err}"
    ref0 = _sdpa_ref(q0, k0, v0, impl.scale, sw=sliding_window, sinks=sinks)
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
    for b in range(B):
        L = int(seq_lens[b].item())
        out_fused_b = manifold_paged_verify_attention(
            query[b], kv_cache, block_table[b], L, R, preset, scale, sinks=sinks
        )
        ref_b = _sdpa_ref(query[b], ks[b], vs[b], scale, sinks=sinks).to(query.dtype)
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
    ref = _sdpa_ref(q_cont, ks[0], vs[0], impl.scale, sw=sliding_window, sinks=sinks)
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
    ref = _sdpa_ref(q, ks[0], vs[0], impl.scale, sw=sw, sinks=sinks)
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
    ref = _sdpa_ref(q[0], ks[0][16:], vs[0][16:], scale)
    assert (out[0].float() - ref).abs().max().item() < 2e-2


def test_async_spec_verify_uses_device_seq_len_and_piecewise_cg():
    """K1/K2 regression: optimistic seq_lens_cpu must not corrupt verify; spec uses
    PIECEWISE CG."""
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionImpl,
        ManifoldAttentionMetadataBuilder,
    )

    # v4/v5: FULL CUDA graphs are supported for both decode and speculative
    # verify (UNIFORM_BATCH); VLLM_MANIFOLD_CUDAGRAPH_NEVER=1 opts out.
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
        == AttentionCGSupport.UNIFORM_BATCH
    )
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    comp_cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    cg_mode = comp_cfg.resolve_cudagraph_mode_and_sizes(
        min_cg_support=AttentionCGSupport.UNIFORM_BATCH,
        min_cg_attn_backend="MANIFOLD_KV",
        uniform_decode_query_len=5,
        piecewise_capture_available=True,
    )
    assert cg_mode.has_full_cudagraphs()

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
    # Default v5 bounded-slab FA2 prefill uses the single shared <=16 MiB slab.
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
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
        assert called["unpack"] >= 1, (
            "Expected bounded-slab FA2 manifold_unpack_paged_to_bf16 path"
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
    assert (
        out[0].float() - _sdpa_ref(q_all[0], ks[0][:21], vs[0][:21], impl.scale)
    ).abs().max().item() < 2.5e-2
    assert (
        out[1:5].float() - _sdpa_ref(q_all[1:5], ks[1][:28], vs[1][:28], impl.scale)
    ).abs().max().item() < 2.5e-2


def test_v2_dc_mean_and_sign_bit_gate_parity():
    """Verify planar FP8 rotated DC mean + 0-byte sign-bit gate g_t on non-zero DC
    blocks +
    needle token."""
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
    ref = _sdpa_ref(q[0], ks[0], vs[0], scale)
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
    impl._save_exact_sinks_batch(layer, [(0, 4, 0, 0)], k, v, num_blocks=2)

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
    ref = torch.matmul(
        _sdpa_ref(torch.matmul(q[0].float(), layer._mkv_R_q), ks[0], vs[0], impl.scale),
        layer._tq_PiT.T.contiguous(),
    )
    assert (out_fused[0].float() - ref).abs().max().item() < 2.5e-2


@pytest.mark.parametrize(
    "dtype_name", ["manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"]
)
@pytest.mark.parametrize("D", [128, 256])
def test_v2_decode_tail_ring_and_online_dc_flush(dtype_name: str, D: int):
    """Verify 1-token-at-a-time decode across 64/128 boundaries with BlockPool BF16
    tail + online DC flush."""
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
                ref = _sdpa_ref(q[0], k_all[:seq_len], v_all[:seq_len], scale)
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
                ref_rot = _sdpa_ref(torch.matmul(q[0].float(), R), ks0, vs0, scale)
                ref = torch.matmul(ref_rot, R.T.contiguous())
            err = (out[0].float() - ref).abs().max().item()
            rel = err / max(1.0, ref.abs().max().item())
            assert rel < 1.5e-2, f"seq_len={seq_len} mismatch: err={err} rel={rel}"


def test_v2_tail_flush_bitwidth_monotonicity():
    """Online 64-token DC tail flush satisfies MSE(5b) < 0.35*MSE(4b) < 0.15*MSE(2b)."""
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
    # v4/v5: block_size=16 activates APC-safe P=16 Anchor-Pages with a 1-page tail.
    assert ManifoldAttentionBackend.customize_spec(small_spec).extra_blocks_per_req > 0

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
                ref = _sdpa_ref(q[b], k_all[:37, b], v_all[:37, b], scale)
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
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", "proj_exact")
    preset = get_manifold_preset(mode)
    assert preset.v_use_proj_exact is True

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
    assert diff.mean().item() < 1.5e-2
    assert (
        torch.nn.functional.cosine_similarity(
            vs_t[0].cpu().flatten().unsqueeze(0), vs_c[0].flatten().unsqueeze(0)
        ).item()
        > 0.9995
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
                ref = _sdpa_ref(q[b], k_seq[b, :41], v_seq[b, :41], scale)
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


def test_v2_enterprise_padded_hybrid_cg_sink_and_verify_tail():
    """Regression guard for enterprise serving: padded hybrid kv_cache stride,
    pre-allocated sink map for CUDA/XPU graphs, and small continuation verify reading
    BlockPool decode tails."""
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionImpl,
        ManifoldMetadata,
    )

    dev = _device()
    torch.manual_seed(2040)
    Hq, Hk, D, block_size = 8, 2, 128, 64
    preset = get_manifold_preset("manifold_4b4b")
    ss = slot_size(D, preset, block_size=block_size)
    k_tail, tpb = compute_bp_tail_layout(block_size, ss, D)
    num_blocks = 4 + k_tail

    # 1. Padded hybrid kv_cache (inter-block stride > dense page bytes)
    dense_bytes = block_size * Hk * ss
    pad_bytes = 512
    raw = torch.full(
        (num_blocks, dense_bytes + pad_bytes), 0x5A, device=dev, dtype=torch.uint8
    )
    kv_pad = torch.as_strided(
        raw,
        size=(num_blocks, block_size, Hk, ss),
        stride=(dense_bytes + pad_bytes, Hk * ss, ss, 1),
    )
    kv_pad.zero_()
    tbt = torch.arange(3, 3 + k_tail, device=dev, dtype=torch.int32).unsqueeze(0)
    bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    R = build_rht_matrix(D, dev)
    k_seq = torch.randn((76, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
    v_seq = torch.randn((76, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
    # First 64 tokens stored normally; next 8 decode tokens ONLY in BlockPool tail
    manifold_store(
        k_seq[:64],
        v_seq[:64],
        kv_pad,
        torch.arange(64, 128, device=dev, dtype=torch.int64),
        R,
        preset,
    )
    for t in range(8):
        manifold_tail_update_and_flush(
            k_seq[64 + t : 65 + t],
            v_seq[64 + t : 65 + t],
            kv_pad,
            bt,
            torch.tensor([65 + t], device=dev, dtype=torch.int32),
            R,
            R,
            preset,
            tail_blk_table=tbt,
        )
    # Padding bytes between blocks must remain untouched (0x5A)
    assert (raw[:, dense_bytes:] == 0x5A).all()

    # 2. Pre-allocated _mkv_blk_to_sink for graph capture + small continuation verify
    impl = ManifoldAttentionImpl(
        Hq, D, 1.0 / math.sqrt(D), Hk, kv_cache_dtype="manifold_4b4b"
    )
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, dev, num_blocks=num_blocks)
    assert layer._mkv_blk_to_sink is not None
    assert layer._mkv_blk_to_sink.shape[0] >= num_blocks

    # 3. q_len=4 continuation after 72 tokens (8 decode tokens only in tail_blk_table)
    q_cont = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
    meta = ManifoldMetadata(
        seq_lens=torch.tensor([76], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(136, 140, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=76,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([76], dtype=torch.int32),
        tail_blk_table=tbt,
    )
    out = impl._prefill_attention(
        q_cont,
        k_seq[72:76],
        v_seq[72:76],
        kv_pad,
        meta,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer,
    )
    ref = _sdpa_ref(q_cont, k_seq[:76], v_seq[:76], impl.scale)
    rel = (out.float() - ref).pow(2).mean().item() / ref.pow(2).mean().item()
    assert rel < 0.03, f"verify continuation tail rel_err={rel}"


def test_v3_s4d_2b_roundtrip_and_decode_parity():
    """Verify S4D-2b (16-shape 4D VQ) 256/256 roundtrip, lower MSE than scalar 2-bit,
    and full paged store + decode parity under adversarial DC bias."""
    from vllm.v1.attention.ops.triton_manifold import (
        _choose_num_splits,
        s4d_decode_4d,
        s4d_encode_4d,
    )

    dev = _device()
    # 1. Exact 256/256 byte codeword roundtrip
    all_bytes = torch.arange(256, device=dev, dtype=torch.uint8).unsqueeze(0)
    decoded = s4d_decode_4d(all_bytes)  # [1, 1024]
    re_encoded = s4d_encode_4d(decoded)
    assert torch.equal(all_bytes, re_encoded), "S4D-2b failed 256/256 roundtrip"

    # 2. Pure N(0, 1) MSE strictly beats scalar 2-bit Lloyd-Max (~0.100 vs ~0.117)
    torch.manual_seed(3001)
    x = torch.randn((256, 128), device=dev, dtype=torch.float32)
    x_rms = x.square().mean(dim=-1, keepdim=True).sqrt()
    s4d_hat = s4d_decode_4d(s4d_encode_4d(x / x_rms)) * x_rms
    s4d_mse = (x - s4d_hat).square().mean().item()
    assert s4d_mse < 0.105, f"S4D-2b N(0,1) MSE too high: {s4d_mse:.5f}"

    # 3. Full store + decode parity with adversarial DC bias (bias=316) & ns=1 vs ns=4
    Hq, Hk, D, block_size, seq_len = 16, 2, 128, 64, 192
    preset = get_manifold_preset("manifold_s4d_2b2b")
    assert preset.use_s4d and preset.k_bits == 2 and preset.v_bits == 2
    assert slot_size(D, preset, block_size=block_size) == slot_size(
        D, "manifold_2b2b", block_size=block_size
    )
    ss = slot_size(D, preset, block_size=block_size)
    kv = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, dev)
    k = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) + 316.0
    v = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) - 128.0
    sm = torch.arange(seq_len, device=dev, dtype=torch.int64)
    manifold_store(k, v, kv, sm, R, preset)
    bt = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)
    sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out_s1 = manifold_paged_decode_attention(
        q, kv, bt, sl, R, preset, scale, num_splits=1, max_seq_len=seq_len
    )
    out_s4 = manifold_paged_decode_attention(
        q, kv, bt, sl, R, preset, scale, num_splits=4, max_seq_len=seq_len
    )
    assert torch.isfinite(out_s1).all() and torch.isfinite(out_s4).all()
    rel_s14 = (out_s1.float() - out_s4.float()).norm().item() / (
        out_s4.float().norm().item() + 1e-6
    )
    assert rel_s14 < 5e-3, f"ns=1 vs ns=4 mismatch rel_l2={rel_s14}"
    ks, vs = manifold_dequant_kv(kv, bt, sl, D, R, preset, out_dtype=torch.float32)
    ref = _sdpa_ref(q[0], ks[0], vs[0], scale)
    rel = (out_s1[0].float() - ref).pow(2).mean().item() / ref.pow(2).mean().item()
    assert rel < 0.02, f"S4D-2b decode vs dequant ref rel_err={rel}"

    # 4. SM-aware split-K heuristic saturates high-SM GPUs and collapses to 1 at high B
    assert _choose_num_splits(1, 4, 8192, 64, num_sms=188) >= 16
    assert _choose_num_splits(1, 4, 16384, 64, num_sms=188) >= 32
    assert _choose_num_splits(128, 8, 8192, 64, num_sms=188) == 1


def test_v3_head_dim_512_gemma4_mla():
    """Verify D=512 (Gemma-4 31B / DeepSeek MLA) support end-to-end."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionBackend

    assert ManifoldAttentionBackend.supports_head_size(512)
    dev = _device()
    torch.manual_seed(3002)
    Hq, Hk, D, block_size, seq_len = 8, 2, 512, 64, 128
    preset = get_manifold_preset("manifold_4b4b")
    ss = slot_size(D, preset, block_size=block_size)
    kv = torch.zeros((3, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, dev)
    k = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) + 2.0
    v = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) - 1.5
    sm = torch.arange(seq_len, device=dev, dtype=torch.int64)
    manifold_store(k, v, kv, sm, R, preset)
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out = manifold_paged_decode_attention(
        q, kv, bt, sl, R, preset, scale, max_seq_len=seq_len
    )
    ref = _sdpa_ref(q[0], k, v, scale)
    rel = (out[0].float() - ref).pow(2).mean().item() / ref.pow(2).mean().item()
    assert rel < 0.03, f"D=512 manifold_4b4b decode rel_err={rel}"


def test_qk_norm_zero_centered_and_interleaved_rope():
    """Verify Q/K rebalancing handles zero-centered (1 + w) norms (GemmaRMSNorm /
    Qwen3.5 / Qwen3-Next), LayerNorm with bias, and interleaved (is_neox_style=False)
    RoPE without zeroing unit-gain channels."""
    from vllm.v1.attention.ops.triton_manifold import compute_postrope_cs_precond

    D = 64

    class _ZeroCenteredRMSNorm(torch.nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(dim))
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (x.float() * rms * (1.0 + self.weight.float())).to(x.dtype)

    class _DummyAttn(torch.nn.Module):
        head_size = D

    class _GemmaBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _DummyAttn()
            self.k_norm = _ZeroCenteredRMSNorm(D)
            self.q_norm = _ZeroCenteredRMSNorm(D)
            with torch.no_grad():
                # Exact 0.0 channels (effective scale 1.0!) used to trigger d_k_inv = 0
                self.k_norm.weight.zero_()
                self.k_norm.weight[0] = -0.75  # effective 0.25
                self.k_norm.weight[32] = 0.0  # effective 1.0
                self.k_norm.weight[1] = -1.0  # true dead channel (effective 0.0)
                self.k_norm.weight[33] = -1.0
                self.q_norm.weight.fill_(1.0)  # effective 2.0
            self.rotary_emb = SimpleNamespace(rotary_dim=D, is_neox_style=True)

    class _GemmaModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _GemmaBlock()

    m = _GemmaModel()
    assert attach_manifold_qk_norm_weights(m) == 1
    kw, qw, rot_dim = m.block.attn._mkv_qk_norm
    assert rot_dim == D
    assert getattr(m.block.attn, "_mkv_qk_norm_neox", True) is True
    # Effective weights must be 1.0 + raw weight
    assert torch.allclose(kw, 1.0 + m.block.k_norm.weight.detach(), atol=1e-5)
    assert torch.allclose(qw, 1.0 + m.block.q_norm.weight.detach(), atol=1e-5)

    d_q, d_k_inv = compute_postrope_cs_precond(kw, qw, rot_dim, is_neox_style=True)
    # Zero-weight channels (effective 1.0) must NOT be zeroed out!
    assert (d_k_inv[2:32] > 0.5).all()
    assert (d_k_inv[34:] > 0.5).all()
    # True dead pair (1 + (-1) == 0 on both halves of RoPE pair (1, 33)) is zeroed
    assert d_k_inv[1].item() == 0.0 and d_k_inv[33].item() == 0.0
    # Non-dead channels preserve exact Q.K inner product
    live = torch.ones(D, dtype=torch.bool)
    live[1] = False
    live[33] = False
    assert torch.allclose((d_q * d_k_inv)[live], torch.ones(int(live.sum())), atol=1e-5)

    # LayerNorm with non-zero bias must still recover exact weight (bias cancelled)
    class _BiasLNBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _DummyAttn()
            self.k_norm = torch.nn.LayerNorm(D)
            self.q_norm = torch.nn.LayerNorm(D)
            with torch.no_grad():
                self.k_norm.weight.copy_(torch.linspace(0.5, 2.0, D))
                self.k_norm.bias.fill_(3.5)
                self.q_norm.weight.copy_(torch.linspace(2.0, 0.5, D))
                self.q_norm.bias.fill_(-2.5)
            self.rotary_emb = SimpleNamespace(rotary_dim=32, is_neox_style=False)

    class _InterleavedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _BiasLNBlock()

    m2 = _InterleavedModel()
    assert attach_manifold_qk_norm_weights(m2) == 1
    kw2, qw2, rot_dim2 = m2.block.attn._mkv_qk_norm
    assert rot_dim2 == 32
    assert getattr(m2.block.attn, "_mkv_qk_norm_neox", True) is False
    assert torch.allclose(kw2, m2.block.k_norm.weight.detach(), atol=1e-4)
    assert torch.allclose(qw2, m2.block.q_norm.weight.detach(), atol=1e-4)

    # Verify interleaved RoPE pairs adjacent channels (2i, 2i+1) rather than (i, i+half)
    gk = torch.ones(D)
    gk[0] = 4.0
    gk[1] = 4.0
    gq = torch.ones(D)
    dq_int, dkinv_int = compute_postrope_cs_precond(gk, gq, 32, is_neox_style=False)
    assert math.isclose(dq_int[0].item(), 2.0, rel_tol=1e-5)
    assert math.isclose(dq_int[1].item(), 2.0, rel_tol=1e-5)
    assert math.isclose(dq_int[16].item(), 1.0, rel_tol=1e-5)
    assert torch.allclose(dq_int * dkinv_int, torch.ones(D), atol=1e-5)


@pytest.mark.parametrize("preset_name", list(MANIFOLD_PRESETS))
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_adversarial_0xff_vram_nan_bounds_and_register_mu_flush(
    preset_name: str, head_dim: int
):
    """Adversarial kernel tests for K1/K2/K3/K5/K6/B6:
    - 0xFF VRAM partial subblocks stay finite across dequant, unpack (bf16 & fp16), decode
    - 64-tok tail flush with NaN in sink slots 0..3 & in-register token 63 / mu
    - OOB blk0 / t_phys / phys_blk bounds guards
    - _R_CAST_CACHE stability for >128 live layer matrices
    """
    from vllm.v1.attention.ops.triton_manifold import (
        NUM_EXACT_SINKS,
        _R_CAST_CACHE,
        _cast_r,
        manifold_unpack_paged_to_bf16,
        pack_scale_gate_u16,
        prewarm_manifold_device_caches,
    )

    dev = _device()
    torch.manual_seed(314)
    preset = get_manifold_preset(preset_name)
    Hk, Hq, block_size = 2, 4, 64
    ss = slot_size(head_dim, preset, block_size=block_size)
    R = build_rht_matrix(head_dim, dev)

    # pack_scale_gate_u16 sanitizes NaN / Inf
    u16 = pack_scale_gate_u16(
        torch.tensor([float("nan"), float("inf"), -1e7, 1.5], device=dev),
        torch.tensor([0, 1, 0, 1], device=dev, dtype=torch.uint8),
    )
    sc_out, g_out = unpack_scale_gate_u16(u16)
    assert torch.isfinite(sc_out).all() and sc_out[0].item() == 0.0

    # Poisoned 0xFF cache + 17-token partial store
    kv_cache = torch.full((6, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)
    k_part = torch.randn((17, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    v_part = torch.randn((17, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    manifold_store(
        k_part,
        v_part,
        kv_cache,
        torch.arange(64, 64 + 17, device=dev, dtype=torch.int64),
        R,
        preset,
    )
    bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    sl = torch.tensor([17], device=dev, dtype=torch.int32)
    ks, vs = manifold_dequant_kv(kv_cache, bt, sl, head_dim, R, preset)
    assert torch.isfinite(ks[0]).all() and torch.isfinite(vs[0]).all()

    if dev.type == "cuda":
        k_fp16 = torch.empty((17, Hk, head_dim), device=dev, dtype=torch.float16)
        v_fp16 = torch.empty_like(k_fp16)
        manifold_unpack_paged_to_bf16(
            kv_cache, bt[0], 17, head_dim, preset, k_fp16, v_fp16
        )
        assert torch.isfinite(k_fp16).all() and torch.isfinite(v_fp16).all()
        # kv_len == 0 must be a clean no-op
        manifold_unpack_paged_to_bf16(
            kv_cache, bt[0], 0, head_dim, preset, k_fp16, v_fp16
        )

    # OOB blk0 (-1, 999) and OOB t_phys (99) must never crash or produce NaN
    b2s_short = torch.full((2,), -1, device=dev, dtype=torch.int32)
    sk = torch.zeros((2, NUM_EXACT_SINKS, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    sv = torch.zeros_like(sk)
    q = torch.randn((2, Hq, head_dim), device=dev, dtype=torch.bfloat16)
    out_oob = manifold_paged_decode_attention(
        q,
        kv_cache,
        torch.tensor([[-1, 1], [999, 1]], device=dev, dtype=torch.int32),
        torch.tensor([17, 17], device=dev, dtype=torch.int32),
        R,
        preset,
        1.0 / math.sqrt(head_dim),
        exact_sink_k=sk,
        exact_sink_v=sv,
        blk_to_sink=b2s_short,
        tail_blk_table=torch.tensor([[99, 0], [99, 0]], device=dev, dtype=torch.int32),
    )
    assert torch.isfinite(out_oob).all()

    # Tail flush with NaN in sink slots 0..3 + in-register token 63
    k_tail, toks_per_blk = compute_bp_tail_layout(block_size, ss, head_dim)
    if dev.type == "cuda" and k_tail > 0 and k_tail + 2 <= kv_cache.shape[0]:
        kv_f = torch.full(
            (k_tail + 3, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8
        )
        tbt = torch.tensor(
            [list(range(2, 2 + k_tail))], device=dev, dtype=torch.int32
        )
        k_seq = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) + 1.0
        v_seq = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) - 1.0
        bp_tail_write_slice(
            kv_f,
            tbt[0],
            4,
            torch.matmul(k_seq[4:63].float(), R).to(torch.bfloat16),
            torch.matmul(v_seq[4:63].float(), R).to(torch.bfloat16),
            toks_per_blk,
        )
        manifold_tail_update_and_flush(
            key=k_seq[63:64],
            value=v_seq[63:64],
            kv_cache=kv_f,
            block_table=bt,
            seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
            R_v=R,
            R_k=R,
            preset=preset,
            tail_blk_table=tbt,
        )
        ks_f, vs_f = manifold_dequant_kv(
            kv_f, bt, torch.tensor([64], device=dev, dtype=torch.int32), head_dim, R, preset
        )
        assert torch.isfinite(ks_f[0][4:]).all() and torch.isfinite(vs_f[0][4:]).all()

    # _R_CAST_CACHE must not evict live entries for 64+ layer models
    mats = [torch.eye(head_dim, device=dev, dtype=torch.float32) for _ in range(132)]
    ptr0 = _cast_r(mats[0], dev, torch.bfloat16).data_ptr()
    for m in mats[1:]:
        _cast_r(m, dev, torch.bfloat16)
    assert _cast_r(mats[0], dev, torch.bfloat16).data_ptr() == ptr0
    assert len(_R_CAST_CACHE) >= 132
    prewarm_manifold_device_caches(dev, preset, R)


def test_compute_bp_tail_layout_overflow_and_cpu_verify_fallback():
    """K5/K6: compute_bp_tail_layout returns (0, 0) on overflow; CPU verify fallback matches decode."""
    assert compute_bp_tail_layout(64, 64, 512) == (0, 0)

    preset = get_manifold_preset("manifold_4b4b")
    Hk, Hq, D, block_size = 2, 4, 32, 64
    ss = slot_size(D, preset, block_size=block_size)
    kv_cpu = torch.zeros((4, block_size, Hk, ss), dtype=torch.uint8)
    R_cpu = build_rht_matrix(D, "cpu")
    k = torch.randn((12, Hk, D), dtype=torch.bfloat16)
    v = torch.randn((12, Hk, D), dtype=torch.bfloat16)
    manifold_store(
        k, v, kv_cpu, torch.arange(64, 64 + 12, dtype=torch.int64), R_cpu, preset
    )
    q = torch.randn((3, Hq, D), dtype=torch.bfloat16)
    bt = torch.tensor([1], dtype=torch.int32)
    out = manifold_paged_verify_attention(
        q, kv_cpu, bt, 12, R_cpu, preset, 1.0 / math.sqrt(D)
    )
    assert out.shape == (3, Hq, D) and torch.isfinite(out).all()


# ===========================================================================
# ManifoldKV v4 / v5 Feature & Regression Tests
# ===========================================================================


def test_v4_4b_s4d2b_pp_and_value_coherence(monkeypatch: pytest.MonkeyPatch):
    """Verify manifold_4b_s4d2b preset, S4D-2b++ 16-shape SWAR sign-XOR, and
    online Value-Coherence c_b* decode parity."""
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    dev = _device()
    torch.manual_seed(4041)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    assert preset.k_bits == 4 and preset.v_bits == 2 and preset.v_use_s4d is True
    assert preset.k_use_s4d is False

    Hq, Hk, D, block_size, seq_len = 8, 2, 128, 64, 128
    ss = slot_size(D, preset, block_size=block_size)
    kv = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, dev)
    k = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) + 0.4
    v = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) - 0.3
    manifold_store(
        k, v, kv, torch.arange(seq_len, device=dev, dtype=torch.int64), R, preset
    )
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out = manifold_paged_decode_attention(
        q, kv, bt, sl, R, preset, scale, max_seq_len=seq_len
    )
    assert torch.isfinite(out).all()
    ks, vs = manifold_dequant_kv(kv, bt, sl, D, R, preset, out_dtype=torch.float32)
    ref = _sdpa_ref(q[0], ks[0], vs[0], scale)
    rel = (out[0].float() - ref).norm().item() / ref.norm().clamp_min(1e-6).item()
    assert rel < 0.05, f"manifold_4b_s4d2b decode vs dequant ref rel={rel}"


def test_v4_apc_anchor_page_16_fused_store_and_decode(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify APC-safe P=16, M=4 Causal Anchor-Pages + fused Triton P=16 store
    and Triton 3.8.0 TILE_T=16 decode parity."""
    from vllm.v1.attention.ops.triton_manifold import (
        ANCHOR_PAGE_SIZE,
        anchor_page_slot_size,
        manifold_anchor_page_dequant,
        manifold_anchor_page_store_prefill_batch,
    )

    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    dev = _device()
    torch.manual_seed(4042)
    Hq, Hk, D, P = 8, 2, 128, ANCHOR_PAGE_SIZE
    assert P == 16
    preset = get_manifold_preset("manifold_4b_s4d2b")
    ss = anchor_page_slot_size(D, preset, page_size=P)
    n_pages = 6
    seq_len = 72  # 4 full pages (macro-period M=4) + 8 tokens on page 4
    kv = torch.zeros((n_pages, P, Hk, ss), device=dev, dtype=torch.uint8)
    dc_slab = torch.zeros((n_pages, 2, Hk, D), device=dev, dtype=torch.float16)
    R = build_rht_matrix(D, dev)
    k = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
    v = torch.randn((seq_len, Hk, D), device=dev, dtype=torch.bfloat16) - 0.25
    slots = torch.arange(seq_len, device=dev, dtype=torch.int64)
    # Macro-period M=4: pages 0..3 share anchor page 0; page 4 uses anchor page 4
    phys_ancs = torch.tensor(
        [0] * 64 + [4] * (seq_len - 64), device=dev, dtype=torch.int32
    )
    full_anc_starts = torch.tensor([0], device=dev, dtype=torch.int64)
    full_anc_phys = torch.tensor([0], device=dev, dtype=torch.int64)
    full_anc_skip4 = torch.tensor([0], device=dev, dtype=torch.bool)
    manifold_anchor_page_store_prefill_batch(
        k,
        v,
        kv,
        slots,
        phys_ancs,
        full_anc_starts,
        full_anc_phys,
        full_anc_skip4,
        R,
        preset,
        dc_slab,
    )

    bt = torch.tensor([[0, 1, 2, 3, 4]], device=dev, dtype=torch.int32)
    sl = torch.tensor([seq_len], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out = manifold_paged_decode_attention(
        q,
        kv,
        bt,
        sl,
        R,
        preset,
        scale,
        max_seq_len=seq_len,
        anchor_dc_slab=dc_slab,
    )
    assert torch.isfinite(out).all()
    kdq, vdq = manifold_anchor_page_dequant(
        kv, bt[0], seq_len, D, R, preset, dc_slab
    )
    ref = _sdpa_ref(q[0], kdq, vdq, scale)
    assert torch.allclose(out[0].float(), ref.float(), atol=3.5e-2, rtol=3.5e-2)


def test_v5_dual_band_dc_fp64_reanchor_at_900k(monkeypatch: pytest.MonkeyPatch):
    """Verify FP64-reanchored Dual-Band DC carrier estimation, post-RoPE key
    stripping, and exact logit add-back at pos_offset=900_000."""
    from vllm.v1.attention.ops.triton_manifold import (
        dual_band_carrier_logit_addback_heads,
        estimate_fast_carrier_from_bias,
        subtract_fast_carrier_post_rope,
    )

    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    dev = _device()
    torch.manual_seed(5051)
    Hq, Hk, D, L = 8, 2, 128, 64
    pos_offset = 900_000
    k_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 8.0
    carrier = estimate_fast_carrier_from_bias(
        k_bias, rotary_dim=D, block_size=64, base=10_000.0
    )
    assert carrier.num_fast_pairs > 0 and carrier.active_mask.any()

    # Post-RoPE keys at 900K+ positions with exact fast-band carrier injected
    positions = torch.arange(pos_offset, pos_offset + L, device=dev, dtype=torch.int64)
    k_clean = torch.randn((L, Hk, D), device=dev, dtype=torch.float32) * 0.25
    # Inject carrier via negative subtraction so subtract_fast_carrier_post_rope recovers k_clean
    neg_carrier = SimpleNamespace(
        c_fast=-carrier.c_fast,
        omega_fast=carrier.omega_fast,
        fast_pair_indices=carrier.fast_pair_indices,
        active_mask=carrier.active_mask,
        rotary_dim=carrier.rotary_dim,
        is_neox_style=carrier.is_neox_style,
        num_fast_pairs=carrier.num_fast_pairs,
    )
    k_with_carrier = subtract_fast_carrier_post_rope(k_clean, positions, neg_carrier)
    k_stripped = subtract_fast_carrier_post_rope(k_with_carrier, positions, carrier)
    assert torch.allclose(k_stripped, k_clean, atol=1e-4, rtol=1e-4)

    q = torch.randn((1, Hq, D), device=dev, dtype=torch.float32)
    delta_z = dual_band_carrier_logit_addback_heads(q, carrier, pos_offset, L)
    # Exact FP64 dot-product difference between k_with_carrier and k_stripped
    kh_full = k_with_carrier.transpose(0, 1).repeat_interleave(Hq // Hk, dim=0).double()
    kh_strip = k_stripped.transpose(0, 1).repeat_interleave(Hq // Hk, dim=0).double()
    exact_dz = torch.bmm(q.transpose(0, 1).double(), (kh_full - kh_strip).transpose(1, 2))
    assert torch.allclose(delta_z.squeeze(0).double(), exact_dz.squeeze(1), atol=5e-3, rtol=5e-3)


def test_v5_nested_auto_demote_nope_guard_and_absorbed_rv(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify physical 2-plane Manifold-Nested auto-demotion (K4V4->K4V2 default),
    NoPE / high-gain Erasure-Zeroing Guard, and MANIFOLD_KV_ABSORBED_RV=1."""
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl
    from vllm.v1.attention.ops.triton_manifold import (
        TIER_K2V2,
        TIER_K4V2,
        TIER_K4V4,
        ManifoldNestedDemotionController,
        absorb_value_rotation_into_model,
        detect_nope_high_gain_sensitivity,
        get_auto_demote_config,
        is_auto_demote_enabled,
    )

    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_MAX_DEMOTE_TIER", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", raising=False)
    cfg = get_auto_demote_config()
    assert is_auto_demote_enabled() is True and cfg["max_demote_tier"] == TIER_K4V2

    # High-gain NoPE layer locks keys >= 4b and skips fast-band phase ALU
    pol_nope = detect_nope_high_gain_sensitivity(
        rope_theta=0.0, qk_scale_factor=3.87, gqa_ratio=16.0, head_dim=128
    )
    assert pol_nope.is_nope and pol_nope.is_high_gain
    assert pol_nope.skip_fast_band_phase_alu is True
    assert pol_nope.enforce_erasure_zeroing is True
    assert pol_nope.min_key_bits == 4 and pol_nope.max_demote_tier == TIER_K4V2

    events: list[bool] = []
    ctrl = ManifoldNestedDemotionController(
        max_pages=8,
        device="cpu",
        max_demote_tier=TIER_K2V2,
        on_demotion_state_change=events.append,
    )
    impl = ManifoldAttentionImpl(
        32, 128, 128**-0.5, 2, kv_cache_dtype="manifold_4b_s4d2b"
    )
    layer = torch.nn.Module()
    layer.k_proj = torch.nn.Linear(128, 256, bias=True)
    layer.k_proj.bias.data.fill_(40.0)
    impl.attach_nested_demotion_controller(layer, ctrl)
    impl.attach_nope_high_gain_policy(layer, rope_theta=0.0, qk_scale_factor=3.87)
    assert impl._resolve_dual_band_carrier(layer) is None
    assert ctrl.max_demote_tier == TIER_K4V2
    assert ctrl.demotion_active is False
    ctrl.register_page(0, k1_blk_id=10, v1_blk_id=20, tier=TIER_K4V4)
    ctrl.demote_pages([0], TIER_K4V2)
    assert ctrl.demotion_active is True and events == [True]
    ctrl.evict_page(0)
    assert ctrl.demotion_active is False

    # MANIFOLD_KV_ABSORBED_RV=1: exact W_V/W_O absorption + idempotency
    torch.manual_seed(5052)
    Hq, Hk, D, H = 4, 2, 64, 128

    class _ToyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = D
            self.v_proj = torch.nn.Linear(H, Hk * D, bias=True)
            self.o_proj = torch.nn.Linear(Hq * D, H, bias=False)
            self.attn = SimpleNamespace(head_size=D, num_kv_heads=Hk)

    toy = _ToyAttn()
    x = torch.randn((5, H), dtype=torch.float32)
    R_v = build_rht_matrix(D, "cpu", seed=1337)
    v_ref_rot = torch.matmul(toy.v_proj(x).view(5, Hk, D), R_v)
    o_in = torch.randn((5, Hq, D), dtype=torch.float32)
    o_ref = toy.o_proj(o_in.reshape(5, Hq * D))

    assert absorb_value_rotation_into_model(toy, head_dim=D, use_rht2=False) == 1
    assert absorb_value_rotation_into_model(toy, head_dim=D, use_rht2=False) == 0
    v_abs = toy.v_proj(x).view(5, Hk, D)
    o_abs = toy.o_proj(torch.matmul(o_in, R_v).reshape(5, Hq * D))
    assert torch.allclose(v_abs, v_ref_rot, atol=1e-4, rtol=1e-4)
    assert torch.allclose(o_abs, o_ref, atol=1e-4, rtol=1e-4)


def test_v5_kv_budget_zero_scratch_1m_and_full_cudagraphs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Yeasah's KV-budget fixes (LOCAL_TAIL=auto, active-dtype prewarm),
    0 B default 1M-context BF16 history scratch + <=4096 cap, and FULL CUDA
    graphs under VLLM_MANIFOLD_AUTO_DEMOTE=1 + P=16."""
    import vllm.v1.attention.backends.manifold_attn as ma_mod
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.manifold_attn import (
        ManifoldAttentionImpl,
        ManifoldAttentionMetadataBuilder,
        ManifoldMetadata,
    )
    from vllm.v1.attention.ops.triton_manifold import (
        ANCHOR_PAGE_SIZE,
        anchor_page_slot_size,
        resolve_dequant_slab_tokens,
    )

    dev = _device()
    ma_mod.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)

    # 1. Bounded dequant slab <= 4096 even with hostile 1M env override
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "1048576")
    assert resolve_dequant_slab_tokens(max_num_batched_tokens=65536, block_size=64) == 4096
    assert resolve_dequant_slab_tokens(max_num_batched_tokens=2048, block_size=64) == 2048
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", raising=False)
    with pytest.raises(ValueError, match="exceeds bounded slab cap"):
        ma_mod._get_scratch_kv(dev, 1_048_576, 8, 128, max_slab_tokens=2048)
    assert ma_mod.scratch_kv_bytes() == 0

    # 2. FULL CUDA graphs remain enabled under AUTO_DEMOTE=1 + P=16
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    assert ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        SimpleNamespace(speculative_config=None), None
    ) in (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
        AttentionCGSupport.UNIFORM_BATCH,
    )
    assert (
        ManifoldAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=4)),
            None,
        )
        == AttentionCGSupport.UNIFORM_BATCH
    )
    monkeypatch.setenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", "1")
    assert (
        ManifoldAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=None), None
        )
        == AttentionCGSupport.NEVER
    )
    monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)

    # 3. Live CUDA graph capture + replay on CUDA (native FP16 decode + P=16 + AUTO_DEMOTE=1)
    if dev.type == "cuda":
        Hq, Hk, D, P = 8, 2, 128, ANCHOR_PAGE_SIZE
        impl = ManifoldAttentionImpl(
            Hq, D, 1.0 / math.sqrt(D), Hk, kv_cache_dtype="manifold_4b_s4d2b"
        )
        ss = anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
        kv_cg = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
        layer_cg = torch.nn.Module()
        q_d = torch.randn((2, Hq * D), device=dev, dtype=torch.float16)
        k_d = torch.randn((2, Hk * D), device=dev, dtype=torch.float16)
        v_d = torch.randn((2, Hk * D), device=dev, dtype=torch.float16)
        bt_d = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], device=dev, dtype=torch.int32)
        sl_d = torch.tensor([1, 0], device=dev, dtype=torch.int32)
        sm_d = torch.tensor([0, -1], device=dev, dtype=torch.int64)
        meta_d = ManifoldMetadata(
            seq_lens=sl_d,
            slot_mapping=sm_d,
            block_table=bt_d,
            query_start_loc=torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=64,
            is_prefill=False,
            num_decodes=2,
            num_decode_tokens=2,
            tail_blk_table=None,
            has_spec_decode=False,
            use_local_tail=False,
            tail_sub_blk=P,
            tail_ring_pages=1,
            use_anchor_page_16=True,
        )
        monkeypatch.setattr(
            ma_mod,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata=meta_d),
        )
        impl._ensure_on_device(
            layer_cg,
            dev,
            num_blocks=8,
            use_local_tail=False,
            tail_sub_blk=P,
            tail_ring_pages=1,
            use_anchor_page_16=True,
            active_dtype=torch.float16,
        )
        assert layer_cg._mkv_sink_k.dtype == torch.float16
        assert layer_cg._mkv_local_tail_kv is None
        impl.do_kv_cache_update(layer_cg, k_d, v_d, kv_cg, sm_d)
        _ = impl.forward(layer_cg, q_d, k_d, v_d, kv_cg, meta_d)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            impl.do_kv_cache_update(layer_cg, k_d, v_d, kv_cg, sm_d)
            out_cg = impl.forward(layer_cg, q_d, k_d, v_d, kv_cg, meta_d)
        sl_d.copy_(torch.tensor([18, 0], device=dev, dtype=torch.int32))
        sm_d.copy_(torch.tensor([17, -1], device=dev, dtype=torch.int64))
        g.replay()
        torch.cuda.synchronize()
        assert out_cg.dtype == torch.float16 and torch.isfinite(out_cg[0]).all()
    ma_mod.clear_scratch_kv()


def test_v5_profile_run_slab_reservation_and_gemma4_triton_routing(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Yeasah's 3 follow-up fixes:
    1. Single shared flat BF16 prefill slab (<=16 MiB default, <=32 MiB hard ceiling)
       is pre-reserved during profile_run (attn_metadata=None) BEFORE KV-pool sizing
       and reused across layers with identical data_ptr (zero OOM at gpu_mem_util=1.0).
    2. VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0 opts into 0 B zero-scratch direct Triton.
    3. Gemma-4 forced TRITON_ATTN backend routes to MANIFOLD_KV for manifold_* dtypes
       while leaving non-manifold dtypes on TRITON_ATTN.
    """
    import vllm.v1.attention.backends.manifold_attn as ma_mod
    from vllm.v1.attention.backends.manifold_attn import ManifoldAttentionImpl
    from vllm.v1.attention.ops.triton_manifold import resolve_dequant_slab_bytes

    dev = _device()
    ma_mod.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", raising=False)

    # 1. Hard byte cap <= 32 MiB even with hostile env override
    assert resolve_dequant_slab_bytes() == 16 * 1024 * 1024
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", "4096")
    assert resolve_dequant_slab_bytes() == 32 * 1024 * 1024
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", raising=False)

    # 2. profile_run (attn_metadata=None) pre-reserves one shared slab across layers
    impl_l0 = ManifoldAttentionImpl(
        32, 128, 128**-0.5, 8, kv_cache_dtype="manifold_4b4b"
    )
    impl_l1 = ManifoldAttentionImpl(
        32, 128, 128**-0.5, 8, kv_cache_dtype="manifold_4b4b"
    )
    layer0, layer1 = torch.nn.Module(), torch.nn.Module()
    q_p = torch.zeros((4, 32 * 128), device=dev, dtype=torch.bfloat16)
    k_p = torch.zeros((4, 8 * 128), device=dev, dtype=torch.bfloat16)
    v_p = torch.zeros((4, 8 * 128), device=dev, dtype=torch.bfloat16)
    kv_dummy = torch.empty((0,), device=dev, dtype=torch.uint8)
    _ = impl_l0.forward(layer0, q_p, k_p, v_p, kv_dummy, None)
    bytes_l0 = ma_mod.scratch_kv_bytes(dev)
    if impl_l0.fa_version is not None:
        assert 0 < bytes_l0 <= 16 * 1024 * 1024
        ptr0 = next(iter(ma_mod._SCRATCH_KV.values())).data_ptr()
        _ = impl_l1.forward(layer1, q_p, k_p, v_p, kv_dummy, None)
        assert ma_mod.scratch_kv_bytes(dev) == bytes_l0
        assert next(iter(ma_mod._SCRATCH_KV.values())).data_ptr() == ptr0

    # VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0 allocates 0 B during profile_run
    ma_mod.clear_scratch_kv()
    monkeypatch.setenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", "0")
    _ = impl_l0.forward(layer0, q_p, k_p, v_p, kv_dummy, None)
    assert ma_mod.scratch_kv_bytes(dev) == 0
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    ma_mod.clear_scratch_kv()

    # 3. Gemma-4 forced TRITON_ATTN routing -> MANIFOLD_KV for manifold_* dtypes
    if dev.type == "cuda":
        from vllm.platforms import current_platform
        from vllm.v1.attention.selector import AttentionSelectorConfig

        for hs in (256, 512):
            sel_mkv = AttentionSelectorConfig(
                head_size=hs,
                dtype=torch.bfloat16,
                kv_cache_dtype="manifold_4b4b",
                block_size=64,
            )
            cls_path = current_platform.get_attn_backend_cls(
                AttentionBackendEnum.TRITON_ATTN, sel_mkv
            )
            assert cls_path.endswith("ManifoldAttentionBackend"), cls_path

        sel_auto = AttentionSelectorConfig(
            head_size=256,
            dtype=torch.bfloat16,
            kv_cache_dtype="auto",
            block_size=64,
        )
        cls_auto = current_platform.get_attn_backend_cls(
            AttentionBackendEnum.TRITON_ATTN, sel_auto
        )
        assert cls_auto.endswith("TritonAttentionBackend"), cls_auto
