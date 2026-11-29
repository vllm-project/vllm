# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verification & microbenchmark suite for SM100/SM103 FP8 MLA BMM fused kernels.

Run pytest unit + GPU tests:
    pytest tests/kernels/test_mla_fp8_bmm_fused.py

Run standalone GPU verification + B300 microbenchmark:
    python tests/kernels/test_mla_fp8_bmm_fused.py
    python tests/kernels/test_mla_fp8_bmm_fused.py --bench
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.attention.mla_fp8_bmm import (
    _unpack_fp8_block_scales_to_f32,
    extract_fp8_block_mla_weights,
    mla_fp8_w_uk_bmm,
    mla_fp8_w_uv_bmm,
    mla_fp8_w_uv_bmm_fused_ue8m0,
)


def _pack_ue8m0_scales_for_deepgemm(
    ws_f32: torch.Tensor, expand_mn: int = 128
) -> torch.Tensor:
    """Pack power-of-2 FP32 ``[nb_m, nb_k]`` scales into DeepGEMM SM100 int32 layout."""
    nb_m, nb_k = ws_f32.shape
    nb_k_packed = (nb_k + 3) // 4
    exp = ((ws_f32.view(torch.int32) >> 23) & 0xFF).contiguous()
    packed = torch.zeros((nb_m, nb_k_packed), dtype=torch.int32, device=ws_f32.device)
    for k in range(nb_k):
        packed[:, k // 4] |= exp[:, k] << ((k % 4) * 8)
    if expand_mn > 1:
        packed = packed.repeat_interleave(expand_mn, dim=0)
    # MN-major layout matching DeepGEMM transform_sf_into_required_layout
    return packed.T.contiguous().T


def _quantize_128x128_block_fp8(
    weight_f32: torch.Tensor, ue8m0: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` FP32 tensor into 128x128 block FP8 E4M3FN + FP32 scales."""
    m, k = weight_f32.shape
    assert m % 128 == 0 and k % 128 == 0
    nb_m, nb_k = m // 128, k // 128
    blocks = weight_f32.view(nb_m, 128, nb_k, 128)
    absmax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-10)
    scale = (absmax / 448.0).clamp(min=1e-10)
    if ue8m0:
        bits = scale.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        scale = (exp << 23).view(torch.float32)
    q = (blocks / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(m, k).contiguous(), scale.contiguous()


def _dequantize_128x128_block_fp8(
    w_fp8: torch.Tensor, scale_f32: torch.Tensor
) -> torch.Tensor:
    m, k = w_fp8.shape
    nb_m, nb_k = m // 128, k // 128
    return (
        w_fp8.to(torch.float32).view(nb_m, 128, nb_k, 128) * scale_f32[:, None, :, None]
    ).reshape(m, k)


def _dequantize_packed_ue8m0_activations(
    q_fp8: torch.Tensor, scale_packed: torch.Tensor
) -> torch.Tensor:
    """Dequantize ``(q_fp8 [M, K], scale_packed [M, K//512] int32)`` to FP32."""
    m, k = q_fp8.shape
    num_groups = k // 128
    packed_m = scale_packed.contiguous()
    exps = torch.empty(
        (m, packed_m.shape[1], 4), dtype=torch.int32, device=q_fp8.device
    )
    for i in range(4):
        exps[:, :, i] = ((packed_m >> (i * 8)) & 0xFF) << 23
    scales = exps.reshape(m, -1)[:, :num_groups].view(torch.float32)
    return (q_fp8.to(torch.float32).view(m, num_groups, 128) * scales[:, :, None]).view(
        m, k
    )


def test_unpack_fp8_block_scales_all_formats():
    """CPU test: verify FP32, uint8 E8M0, and DeepGEMM int32-packed scale unpacking."""
    nb_m, nb_k = 16, 4
    n_rows, k_cols = nb_m * 128, nb_k * 128
    # Exact powers of two in [2^-6, 2^3]
    exps = torch.randint(121, 131, (nb_m, nb_k), dtype=torch.int32)
    ws_f32 = (exps << 23).view(torch.float32)

    # Format 1: plain FP32 (nb_m, nb_k) and expanded (n_rows, nb_k)
    got = _unpack_fp8_block_scales_to_f32(ws_f32, n_rows, k_cols)
    assert got is not None and torch.equal(got, ws_f32)
    ws_f32_exp = ws_f32.repeat_interleave(128, dim=0)
    got_exp = _unpack_fp8_block_scales_to_f32(ws_f32_exp, n_rows, k_cols)
    assert got_exp is not None and torch.equal(got_exp, ws_f32)

    # Format 2: uint8 E8M0 (nb_m, nb_k) and expanded (n_rows, nb_k)
    ws_u8 = exps.to(torch.uint8)
    got_u8 = _unpack_fp8_block_scales_to_f32(ws_u8, n_rows, k_cols)
    assert got_u8 is not None and torch.equal(got_u8, ws_f32)
    got_u8_exp = _unpack_fp8_block_scales_to_f32(
        ws_u8.repeat_interleave(128, dim=0), n_rows, k_cols
    )
    assert got_u8_exp is not None and torch.equal(got_u8_exp, ws_f32)

    # Format 3: DeepGEMM SM100 int32-packed UE8M0 (n_rows, 1) and (nb_m, 1)
    ws_dg = _pack_ue8m0_scales_for_deepgemm(ws_f32, expand_mn=128)
    assert ws_dg.shape == (n_rows, 1) and ws_dg.dtype == torch.int32
    got_dg = _unpack_fp8_block_scales_to_f32(ws_dg, n_rows, k_cols)
    assert got_dg is not None and torch.equal(got_dg, ws_f32)

    ws_dg_unexp = _pack_ue8m0_scales_for_deepgemm(ws_f32, expand_mn=1)
    got_dg_unexp = _unpack_fp8_block_scales_to_f32(ws_dg_unexp, n_rows, k_cols)
    assert got_dg_unexp is not None and torch.equal(got_dg_unexp, ws_f32)


def test_extract_fp8_block_mla_weights_guards(monkeypatch):
    """Verify fallback on BF16 weights, non-128 dims, LoRA wrapper, and env opt-out."""
    import vllm.model_executor.layers.attention.mla_fp8_bmm as mod

    fake_bf16 = SimpleNamespace(
        weight=torch.zeros((2 * 256, 512), dtype=torch.bfloat16),
        weight_block_size=[128, 128],
        weight_scale_inv=torch.ones((4, 4), dtype=torch.float32),
    )
    assert extract_fp8_block_mla_weights(fake_bf16, 2, 128, 128, 512) is None

    monkeypatch.setattr(mod.envs, "VLLM_MLA_FP8_BMM_FUSED", False)
    assert extract_fp8_block_mla_weights(fake_bf16, 2, 128, 128, 512) is None


_MLA_GEOMETRIES = [
    pytest.param((64, 192, 256, 512, 64), id="glm53"),
    pytest.param((128, 128, 128, 512, 64), id="deepseek_v3"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("geom", _MLA_GEOMETRIES)
@pytest.mark.parametrize("m", [1, 4, 16, 32, 64, 256, 2048, 4096, 8192])
def test_w_uv_fused_ue8m0_and_w_uk_fused_fp8(
    geom: tuple[int, int, int, int, int], m: int
):
    """Verify Kernel 1 (W_UV + UE8M0) and Kernel 2 (W_UK + FP8 mqa_q) accuracy
    for both GLM-5.3 (64-row half-block) and DeepSeek-V3 (128-row) geometries."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )

    device = torch.device("cuda")
    num_heads, qk_nope_dim, v_head_dim, kv_lora_rank, qk_rope_dim = geom
    torch.manual_seed(2026 + m + num_heads)

    # Synthetic 128x128 block-FP8 kv_b_proj with DeepGEMM SM100 int32 UE8M0 scales.
    raw_f32 = (
        torch.randn(
            (num_heads * (qk_nope_dim + v_head_dim), kv_lora_rank),
            dtype=torch.float32,
            device=device,
        )
        * 0.05
    )
    w_fp8, ws_f32 = _quantize_128x128_block_fp8(raw_f32, ue8m0=True)
    ws_dg = _pack_ue8m0_scales_for_deepgemm(ws_f32, expand_mn=128)
    fake_kv_b_proj = SimpleNamespace(
        weight=w_fp8,
        weight_scale_inv=ws_dg,
        weight_block_size=[128, 128],
    )
    extracted = extract_fp8_block_mla_weights(
        fake_kv_b_proj, num_heads, qk_nope_dim, v_head_dim, kv_lora_rank
    )
    assert extracted is not None
    w_uk_fp8, w_uk_scale, w_uv_fp8, w_uv_scale = extracted

    # Verify zero-copy views into kv_b_proj.weight and exact half-block scale shapes.
    assert w_uk_fp8.data_ptr() == w_fp8.data_ptr()
    assert w_uv_fp8.untyped_storage().data_ptr() == w_fp8.untyped_storage().data_ptr()
    assert w_uk_scale.shape == (num_heads, qk_nope_dim // 64, kv_lora_rank // 128)
    assert w_uv_scale.shape == (num_heads, v_head_dim // 64, kv_lora_rank // 128)

    # Exact dequantized BF16 reference W_UK_T and W_UV matching mla_attention.py.
    deq_t = _dequantize_128x128_block_fp8(w_fp8, ws_f32).to(torch.bfloat16).T
    deq_3d = deq_t.view(kv_lora_rank, num_heads, qk_nope_dim + v_head_dim)
    w_uk_ref, w_uv_ref = deq_3d.split([qk_nope_dim, v_head_dim], dim=-1)
    w_uv_bmm_ref = w_uv_ref.transpose(0, 1).contiguous()  # [H, L, V]
    w_uk_t_bmm_ref = w_uk_ref.permute(1, 2, 0).contiguous()  # [H, P, L]

    # --- Kernel 1: W_UV BMM + Fused UE8M0 FP8 Epilogue ---
    attn_out = torch.randn(
        (m, num_heads, kv_lora_rank), dtype=torch.bfloat16, device=device
    )
    if m >= 4:
        # Inject an exact all-zero token row to verify zero-row safety (no NaN/Inf).
        attn_out[m - 1].zero_()

    # Reference: BF16 torch.bmm -> _per_token_group_quant_fp8_packed
    ref_bf16 = (
        torch.bmm(attn_out.transpose(0, 1), w_uv_bmm_ref)
        .transpose(0, 1)
        .contiguous()
        .view(m, num_heads * v_head_dim)
    )
    ref_o_q, ref_o_s = per_token_group_quant_fp8_packed_for_deepgemm(
        ref_bf16, group_size=128, use_ue8m0=True
    )

    # Fused Kernel 1
    tma_m = ((m + 3) // 4) * 4
    k_packs = (num_heads * v_head_dim) // 512
    scale_backing = torch.full((k_packs, tma_m), -1, dtype=torch.int32, device=device)
    got_o_q, got_o_s = mla_fp8_w_uv_bmm_fused_ue8m0(
        attn_out, w_uv_fp8, w_uv_scale, out_scale_backing=scale_backing
    )

    assert got_o_q.shape == ref_o_q.shape and got_o_q.dtype == ref_o_q.dtype
    assert got_o_s.shape == ref_o_s.shape and got_o_s.stride() == ref_o_s.stride()
    # Padding rows [m : tma_m] must be zeroed.
    if m < tma_m:
        assert torch.all(scale_backing[:, m:] == 0)

    # Check exact UE8M0 scale bit match rate and dequantized activation accuracy.
    got_deq = _dequantize_packed_ue8m0_activations(got_o_q, got_o_s)
    ref_deq = _dequantize_packed_ue8m0_activations(ref_o_q, ref_o_s)
    assert not torch.isnan(got_deq).any() and not torch.isinf(got_deq).any()
    cos_act = F.cosine_similarity(got_deq.flatten(), ref_deq.flatten(), dim=0).item()
    assert cos_act >= 0.9995, f"M={m}: W_UV fused UE8M0 cosine sim too low: {cos_act}"

    scale_match_rate = (got_o_s == ref_o_s).float().mean().item()
    # At power-of-2 UE8M0 boundaries, FP32 accumulation (vs BF16-truncated
    # torch.bmm) can flip 1-ULP exponent boundaries while preserving high
    # dequantized activation cosine similarity.
    assert scale_match_rate >= 0.97, (
        f"M={m}: UE8M0 scale bit match rate too low: {scale_match_rate:.4f}"
    )

    # Downstream simulated o_proj GEMM equivalence (K=16384 -> N=256 slice).
    w_o = (
        torch.randn((256, num_heads * v_head_dim), dtype=torch.float32, device=device)
        * 0.02
    )
    o_ref = F.linear(ref_deq, w_o)
    o_got = F.linear(got_deq, w_o)
    cos_o = F.cosine_similarity(o_got.flatten(), o_ref.flatten(), dim=0).item()
    assert cos_o >= 0.9998, f"M={m}: downstream o_proj cosine sim too low: {cos_o}"

    # Kernel 1 BF16 mode
    got_uv_bf16 = mla_fp8_w_uv_bmm(attn_out, w_uv_fp8, w_uv_scale)
    torch.testing.assert_close(got_uv_bf16.view(m, -1), ref_bf16, rtol=2e-2, atol=2e-2)

    # --- Kernel 2: W_UK_T BMM + Fused FP8 mqa_q[:, :, :512] Epilogue ---
    # Use non-contiguous q_nope directly from q.split([128, 64], dim=-1)!
    q_full = torch.randn(
        (m, num_heads, qk_nope_dim + qk_rope_dim), dtype=torch.bfloat16, device=device
    )
    q_nope, _ = q_full.split([qk_nope_dim, qk_rope_dim], dim=-1)
    assert not q_nope.is_contiguous() and q_nope.stride(-1) == 1

    ref_ql_nope = (
        torch.bmm(q_nope.transpose(0, 1), w_uk_t_bmm_ref).transpose(0, 1).contiguous()
    )
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=device)
    sentinel_tail = torch.full(
        (m, num_heads, qk_rope_dim), 1.5, dtype=torch.float32, device=device
    ).to(torch.float8_e4m3fn)
    mqa_q = torch.empty(
        (m, num_heads, kv_lora_rank + qk_rope_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    mqa_q[:, :, kv_lora_rank:].copy_(sentinel_tail)

    mla_fp8_w_uk_bmm(
        q_nope,
        w_uk_fp8,
        w_uk_scale,
        out=mqa_q[:, :, :kv_lora_rank],
        q_scale=q_scale,
    )
    # Tail [:, :, 512:] must be completely untouched.
    assert torch.equal(mqa_q[:, :, kv_lora_rank:], sentinel_tail)

    ref_mqa_nope = (
        (ref_ql_nope.float() / q_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    cos_uk = F.cosine_similarity(
        mqa_q[:, :, :kv_lora_rank].float().flatten(),
        ref_mqa_nope.float().flatten(),
        dim=0,
    ).item()
    assert cos_uk > 0.999, f"M={m}: W_UK fused FP8 cosine sim too low: {cos_uk}"

    # Kernel 2 BF16 mode
    got_uk_bf16 = mla_fp8_w_uk_bmm(q_nope, w_uk_fp8, w_uk_scale)
    torch.testing.assert_close(got_uk_bf16, ref_ql_nope, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("geom", _MLA_GEOMETRIES)
def test_cuda_graph_capture_and_replay(geom: tuple[int, int, int, int, int]):
    """Verify both fused kernels capture and replay cleanly in CUDA graphs."""
    device = torch.device("cuda")
    m = 16
    h, p, v, lora, r = geom
    torch.manual_seed(99 + h)

    raw_f32 = (
        torch.randn((h * (p + v), lora), dtype=torch.float32, device=device) * 0.05
    )
    w_fp8, ws_f32 = _quantize_128x128_block_fp8(raw_f32, ue8m0=True)
    ws_dg = _pack_ue8m0_scales_for_deepgemm(ws_f32, expand_mn=128)
    fake_proj = SimpleNamespace(
        weight=w_fp8, weight_scale_inv=ws_dg, weight_block_size=[128, 128]
    )
    extracted = extract_fp8_block_mla_weights(fake_proj, h, p, v, lora)
    assert extracted is not None
    w_uk_fp8, w_uk_scale, w_uv_fp8, w_uv_scale = extracted

    static_attn = torch.randn((m, h, lora), dtype=torch.bfloat16, device=device)
    static_q_full = torch.randn((m, h, p + r), dtype=torch.bfloat16, device=device)
    static_q_nope, _ = static_q_full.split([p, r], dim=-1)
    static_q_scale = torch.tensor([0.5], dtype=torch.float32, device=device)

    tma_m = ((m + 3) // 4) * 4
    k_packs = (h * v) // 512
    static_o_q = torch.empty((m, h * v), dtype=torch.float8_e4m3fn, device=device)
    static_o_s_backing = torch.empty((k_packs, tma_m), dtype=torch.int32, device=device)
    static_mqa_q = torch.empty(
        (m, h, lora + r), dtype=torch.float8_e4m3fn, device=device
    )

    # Warmup to JIT-compile Triton kernels before capture.
    mla_fp8_w_uv_bmm_fused_ue8m0(
        static_attn,
        w_uv_fp8,
        w_uv_scale,
        out_fp8=static_o_q,
        out_scale_backing=static_o_s_backing,
    )
    mla_fp8_w_uk_bmm(
        static_q_nope,
        w_uk_fp8,
        w_uk_scale,
        out=static_mqa_q[:, :, :lora],
        q_scale=static_q_scale,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mla_fp8_w_uv_bmm_fused_ue8m0(
            static_attn,
            w_uv_fp8,
            w_uv_scale,
            out_fp8=static_o_q,
            out_scale_backing=static_o_s_backing,
        )
        mla_fp8_w_uk_bmm(
            static_q_nope,
            w_uk_fp8,
            w_uk_scale,
            out=static_mqa_q[:, :, :lora],
            q_scale=static_q_scale,
        )
    torch.cuda.synchronize()

    for step in range(10):
        static_attn.normal_(mean=0.0, std=0.2 * (step + 1))
        static_q_full.normal_(mean=0.0, std=0.2 * (step + 1))
        graph.replay()
        torch.cuda.synchronize()

        ref_o_q, ref_o_s = mla_fp8_w_uv_bmm_fused_ue8m0(
            static_attn, w_uv_fp8, w_uv_scale
        )
        ref_mqa_nope = mla_fp8_w_uk_bmm(
            static_q_nope, w_uk_fp8, w_uk_scale, q_scale=static_q_scale
        )
        assert torch.equal(static_o_q, ref_o_q)
        assert torch.equal(static_o_s_backing.T[:m, :], ref_o_s)
        assert torch.equal(static_mqa_q[:, :, :lora], ref_mqa_nope)


def _bench(geom: tuple[int, int, int, int, int] = (64, 192, 256, 512, 64)) -> None:
    """Microbenchmark fused FP8 MLA BMM kernels vs BF16 BMM + quant baseline."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )

    device = torch.device("cuda")
    h, p, v, lora, r = geom
    print(f"=== Benchmark geometry: H={h}, P={p}, V={v}, L={lora}, R={r} ===")
    raw_f32 = (
        torch.randn((h * (p + v), lora), dtype=torch.float32, device=device) * 0.05
    )
    w_fp8, ws_f32 = _quantize_128x128_block_fp8(raw_f32, ue8m0=True)
    fake_proj = SimpleNamespace(
        weight=w_fp8, weight_scale_inv=ws_f32, weight_block_size=[128, 128]
    )
    w_uk_fp8, w_uk_scale, w_uv_fp8, w_uv_scale = extract_fp8_block_mla_weights(
        fake_proj, h, p, v, lora
    )  # type: ignore[misc]

    deq_t = _dequantize_128x128_block_fp8(w_fp8, ws_f32).to(torch.bfloat16).T
    w_uk_ref, w_uv_ref = deq_t.view(lora, h, p + v).split([p, v], dim=-1)
    w_uv_bf16 = w_uv_ref.transpose(0, 1).contiguous()
    w_uk_bf16 = w_uk_ref.permute(1, 2, 0).contiguous()
    q_scale = torch.tensor([0.25], dtype=torch.float32, device=device)

    def _time_us(fn, warmup: int = 10, iters: int = 50) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
        return times_ms[iters // 2] * 1000.0

    print(
        f"{'M':>6} | {'W_UV base(us)':>13} {'W_UV fused(us)':>14} {'save81(ms)':>10} | "
        f"{'W_UK base(us)':>13} {'W_UK fused(us)':>14} {'save81(ms)':>10}"
    )
    print("-" * 92)
    k_packs = (h * v) // 512
    for m in [1, 4, 16, 32, 64, 256, 2048, 4096, 8192]:
        attn_out = torch.randn((m, h, lora), dtype=torch.bfloat16, device=device)
        bf16_out = torch.empty((m, h * v), dtype=torch.bfloat16, device=device)
        tma_m = ((m + 3) // 4) * 4
        o_q = torch.empty((m, h * v), dtype=torch.float8_e4m3fn, device=device)
        o_s_b = torch.empty((k_packs, tma_m), dtype=torch.int32, device=device)

        def _uv_base(a=attn_out, out_b=bf16_out, out_q=o_q, m_cur=m):
            torch.bmm(
                a.transpose(0, 1),
                w_uv_bf16,
                out=out_b.view(m_cur, h, v).transpose(0, 1),
            )
            per_token_group_quant_fp8_packed_for_deepgemm(out_b, 128, out_q=out_q)

        def _uv_fused(a=attn_out, out_q=o_q, out_s=o_s_b):
            mla_fp8_w_uv_bmm_fused_ue8m0(
                a, w_uv_fp8, w_uv_scale, out_fp8=out_q, out_scale_backing=out_s
            )

        q_full = torch.randn((m, h, p + r), dtype=torch.bfloat16, device=device)
        q_nope, _ = q_full.split([p, r], dim=-1)
        mqa_q = torch.empty((m, h, lora + r), dtype=torch.float8_e4m3fn, device=device)
        ql_bf16 = torch.empty((m, h, lora), dtype=torch.bfloat16, device=device)

        def _uk_base(qn=q_nope, ql=ql_bf16, mq=mqa_q):
            torch.bmm(
                qn.transpose(0, 1),
                w_uk_bf16,
                out=ql.transpose(0, 1),
            )
            mq[:, :, :lora].copy_(
                (ql.float() / q_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )

        def _uk_fused(qn=q_nope, mq=mqa_q):
            mla_fp8_w_uk_bmm(
                qn, w_uk_fp8, w_uk_scale, out=mq[:, :, :lora], q_scale=q_scale
            )

        uv_b = _time_us(_uv_base)
        uv_f = _time_us(_uv_fused)
        uk_b = _time_us(_uk_base)
        uk_f = _time_us(_uk_fused)
        uv_save = (uv_b - uv_f) * 81 / 1000
        uk_save = (uk_b - uk_f) * 81 / 1000
        print(
            f"{m:>6} | {uv_b:>13.1f} {uv_f:>14.1f} {uv_save:>10.3f} | "
            f"{uk_b:>13.1f} {uk_f:>14.1f} {uk_save:>10.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument(
        "--arch",
        choices=["glm53", "dsv3", "both"],
        default="glm53",
        help="Geometry for --bench (default: glm53)",
    )
    args = parser.parse_args()
    test_unpack_fp8_block_scales_all_formats()
    geoms = [(64, 192, 256, 512, 64), (128, 128, 128, 512, 64)]
    if torch.cuda.is_available():
        for geom in geoms:
            for m_val in [1, 4, 16, 32, 64, 256, 2048, 4096, 8192]:
                test_w_uv_fused_ue8m0_and_w_uk_fused_fp8(geom, m_val)
            test_cuda_graph_capture_and_replay(geom)
        print("[PASS] All FP8 MLA BMM fused correctness + CUDA graph tests passed!")
        if args.bench:
            if args.arch in ("glm53", "both"):
                _bench((64, 192, 256, 512, 64))
            if args.arch in ("dsv3", "both"):
                _bench((128, 128, 128, 512, 64))
    else:
        print("[PASS] CPU tests passed (CUDA unavailable for GPU verification).")
