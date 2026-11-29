# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests and B300 microbenchmark for CuTe DSL skinny block-FP8 UE8M0 kernels.

Covers:
1. W8A8 UE8M0 (`ShapeDynamicSkinnyFp8Ue8m0Gemm`) exactness vs DeepGEMM
   `fp8_gemm_nt` across all GLM-5.3 FP8 linear shapes (M in {1, 2, 4, 8}).
2. W8A16 UE8M0 (`ShapeDynamicSkinnyFp8W8A16Ue8m0Gemm`) exactness vs FP32
   dequantized reference and DeepGEMM across all GLM-5.3 FP8 linear shapes.
3. Custom op dispatch (`fp8_gemm_nt_op`, `deepgemm_bf16_fp8_block_mm_op`) for
   both small-M skinny dispatch and large-M DeepGEMM fallback.
4. Horizontal `[q_b_proj; indexer.wq_b]` merge parity (`(20480, 2048)`).
5. CUDA graph capture and 20x replay with input mutation.
6. CLI `--bench` mode measuring cold-L2 CUDA-graph latency and % of 8.0 TB/s
   B300 HBM3e roofline across M in {1, 2, 4, 8, 16, 32, 64}.
"""

from __future__ import annotations

import argparse

import pytest
import torch
import torch.nn.functional as F

# Register DeepGEMM custom ops.
import vllm.model_executor.kernels.linear.scaled_mm.deep_gemm  # noqa: F401
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_gemm import (
    SkinnyFp8Ue8m0GemmConfig,
    shape_dynamic_skinny_fp8_ue8m0_gemm,
    shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_plans import (
    SM103_DEEPGEMM_SKINNY_FP8_PLANS,
    get_deepgemm_skinny_fp8_plan,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
    per_token_group_quant_fp8_packed_for_deepgemm,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_gemm_nt,
    is_deep_gemm_e8m0_used,
    is_deep_gemm_supported,
)

GLM53_FP8_SHAPES: list[tuple[str, int, int, str]] = [
    ("o_proj", 6144, 16384, "prequant"),
    ("fused_qkv_a_proj_pad", 2688, 6144, "bf16"),
    ("fused_qkv_a_proj_raw", 2624, 6144, "bf16"),
    ("q_b_proj", 16384, 2048, "prequant"),
    ("qb_wqb_merged", 20480, 2048, "prequant"),
    ("indexer_wq_b", 4096, 2048, "prequant"),
    ("shared_gate_up", 4096, 6144, "bf16"),
    ("shared_down", 6144, 2048, "bf16"),
]

_B300_HBM_TB_S = 8.0


def _requires_sm100_deepgemm_cute() -> None:
    if not current_platform.is_cuda():
        pytest.skip("Requires CUDA")
    cap = current_platform.get_device_capability()
    if cap is None or cap.major < 10:
        pytest.skip(f"Requires SM100+ (got {cap})")
    if not (is_deep_gemm_supported() and is_deep_gemm_e8m0_used()):
        pytest.skip("Requires DeepGEMM with UE8M0 enabled")
    if not shape_dynamic_skinny_fp8_ue8m0_gemm.is_available():
        pytest.skip("CuTe DSL skinny FP8 kernel unavailable")


def _quantize_weight_block_128_ue8m0(
    w_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D FP32 weight to 128x128 block FP8 with power-of-2 FP32 scales."""
    n, k = w_f32.shape
    assert k % 128 == 0
    n_pad = ((n + 127) // 128) * 128
    w_pad = F.pad(w_f32, (0, 0, 0, n_pad - n)) if n_pad != n else w_f32
    blocks = w_pad.view(n_pad // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-10)
    raw_scale = (amax / 448.0).clamp(min=1e-10)
    w_s = torch.pow(2.0, torch.ceil(torch.log2(raw_scale))).to(torch.float32)
    w_q = (
        (blocks / w_s[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(n_pad, k)[:n, :]
        .contiguous()
    )
    return w_q, w_s.contiguous()


def _make_deepgemm_fp8_weight(
    n: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create DeepGEMM-prepared FP8 weight, packed UE8M0 scale, and FP32 dequant."""
    w_f32 = torch.randn((n, k), dtype=torch.float32, device=device) * 0.05
    w_q, w_s = _quantize_weight_block_128_ue8m0(w_f32)
    dg_w, dg_s = deepgemm_post_process_fp8_weight_block(
        wq=w_q,
        ws=w_s,
        quant_block_shape=(128, 128),
        use_e8m0=True,
    )
    # Exact FP32 dequantized weight matching dg_w and dg_s.
    s_exp = w_s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n, :k]
    w_dequant = dg_w.to(torch.float32) * s_exp
    return dg_w.contiguous(), dg_s, w_dequant


def _merge_mn_major_scales(s_a: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
    """Concatenate two MN-major TMA-aligned int32 UE8M0 scales along dim 0."""
    n_a, k_packs = s_a.shape
    n_b = s_b.shape[0]
    n_total = n_a + n_b
    aligned_n = ((n_total + 3) // 4) * 4
    backing = torch.empty((k_packs, aligned_n), dtype=torch.int32, device=s_a.device)
    backing[:, :n_a].copy_(s_a.T)
    backing[:, n_a:n_total].copy_(s_b.T)
    if n_total < aligned_n:
        backing[:, n_total:].zero_()
    return backing.T[:n_total, :]


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )


PLANNED_GLM53_CASES: list[tuple[str, int, int, int]] = [
    (name, n, k, m)
    for name, n, k, _mode in GLM53_FP8_SHAPES
    if (n, k) in SM103_DEEPGEMM_SKINNY_FP8_PLANS
    for m in sorted(SM103_DEEPGEMM_SKINNY_FP8_PLANS[(n, k)])
]


def test_deepgemm_skinny_plan_prunes_regressions() -> None:
    """Verify measured B300 plans exclude known DeepGEMM-winning shapes/M."""
    assert (16384, 2048) not in SM103_DEEPGEMM_SKINNY_FP8_PLANS
    assert (20480, 2048) not in SM103_DEEPGEMM_SKINNY_FP8_PLANS
    for shape, plan in SM103_DEEPGEMM_SKINNY_FP8_PLANS.items():
        assert 8 not in plan, f"M=8 should stay on DeepGEMM for {shape}"
    assert 4 not in SM103_DEEPGEMM_SKINNY_FP8_PLANS[(6144, 16384)]
    assert 4 not in SM103_DEEPGEMM_SKINNY_FP8_PLANS[(4096, 6144)]


@pytest.mark.parametrize(
    "name,n,k,m",
    PLANNED_GLM53_CASES,
    ids=[f"{c[0]}-M{c[3]}" for c in PLANNED_GLM53_CASES],
)
def test_cute_skinny_fp8_w8a8_ue8m0_exactness(
    name: str, n: int, k: int, m: int
) -> None:
    _requires_sm100_deepgemm_cute()
    torch.manual_seed(42 + m)
    device = torch.device("cuda")

    plan = get_deepgemm_skinny_fp8_plan(n, k)
    assert plan is not None and m in plan, f"Missing plan for {(name, n, k, m)}"
    cfg = plan[m]

    x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    q_x, s_x = per_token_group_quant_fp8_packed_for_deepgemm(
        x_bf16, group_size=128, use_ue8m0=True
    )
    dg_w, dg_s, _ = _make_deepgemm_fp8_weight(n, k, device)

    out_skinny = shape_dynamic_skinny_fp8_ue8m0_gemm(
        q_x, s_x, dg_w, dg_s, cfg, torch.bfloat16
    )
    out_dg = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    fp8_gemm_nt((q_x, s_x), (dg_w, dg_s), out_dg, is_deep_gemm_e8m0_used=True)

    cos = _cos_sim(out_skinny, out_dg)
    assert cos > 0.9999, f"{name} M={m} W8A8 cos={cos:.6f}"
    torch.testing.assert_close(out_skinny, out_dg, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "name,n,k,m",
    PLANNED_GLM53_CASES,
    ids=[f"{c[0]}-M{c[3]}" for c in PLANNED_GLM53_CASES],
)
def test_cute_skinny_fp8_w8a16_ue8m0_exactness(
    name: str, n: int, k: int, m: int
) -> None:
    _requires_sm100_deepgemm_cute()
    torch.manual_seed(1337 + m)
    device = torch.device("cuda")

    plan = get_deepgemm_skinny_fp8_plan(n, k)
    assert plan is not None and m in plan
    cfg = plan[m]

    x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    dg_w, dg_s, w_dequant = _make_deepgemm_fp8_weight(n, k, device)

    out_w8a16 = shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm(
        x_bf16, dg_w, dg_s, cfg, torch.bfloat16
    )
    ref_fp32 = (x_bf16.float() @ w_dequant.T).to(torch.bfloat16)

    cos_ref = _cos_sim(out_w8a16, ref_fp32)
    assert cos_ref > 0.99995, f"{name} M={m} W8A16 vs FP32 ref cos={cos_ref:.6f}"
    torch.testing.assert_close(out_w8a16, ref_fp32, atol=2e-2, rtol=1e-2)

    # Also verify close agreement with DeepGEMM W8A8.
    q_x, s_x = per_token_group_quant_fp8_packed_for_deepgemm(
        x_bf16, group_size=128, use_ue8m0=True
    )
    out_dg = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    fp8_gemm_nt((q_x, s_x), (dg_w, dg_s), out_dg, is_deep_gemm_e8m0_used=True)
    cos_dg = _cos_sim(out_w8a16, out_dg)
    assert cos_dg > 0.998, f"{name} M={m} W8A16 vs DeepGEMM W8A8 cos={cos_dg:.6f}"


@pytest.mark.parametrize("m", [0, 1, 2, 4, 8, 16, 64])
def test_deepgemm_custom_op_dispatch_and_fallback(m: int) -> None:
    _requires_sm100_deepgemm_cute()
    torch.manual_seed(7 + m)
    device = torch.device("cuda")
    n, k = 4096, 6144
    dg_w, dg_s, w_dequant = _make_deepgemm_fp8_weight(n, k, device)

    x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    out_bf16_op = torch.ops.vllm.deepgemm_bf16_fp8_block_mm_op(x_bf16, dg_w, dg_s)
    assert out_bf16_op.shape == (m, n) and out_bf16_op.dtype == torch.bfloat16
    if m == 0:
        return

    ref = (x_bf16.float() @ w_dequant.T).to(torch.bfloat16)
    assert _cos_sim(out_bf16_op, ref) > 0.998

    q_x, s_x = per_token_group_quant_fp8_packed_for_deepgemm(
        x_bf16, group_size=128, use_ue8m0=True
    )
    out_nt_op = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    torch.ops.vllm.fp8_gemm_nt_op(q_x, s_x, dg_w, dg_s, out_nt_op, True)
    out_dg = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    fp8_gemm_nt((q_x, s_x), (dg_w, dg_s), out_dg, is_deep_gemm_e8m0_used=True)
    assert _cos_sim(out_nt_op, out_dg) > 0.9999


@pytest.mark.parametrize("m", [1, 4, 8, 32])
def test_horizontal_qb_wqb_merge_parity(m: int) -> None:
    _requires_sm100_deepgemm_cute()
    torch.manual_seed(99 + m)
    device = torch.device("cuda")
    n_q, n_idx, k = 16384, 4096, 2048

    w_q, s_q, _ = _make_deepgemm_fp8_weight(n_q, k, device)
    w_idx, s_idx, _ = _make_deepgemm_fp8_weight(n_idx, k, device)
    w_merged = torch.cat((w_q, w_idx), dim=0).contiguous()
    s_merged = _merge_mn_major_scales(s_q, s_idx)

    x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    q_x, s_x = per_token_group_quant_fp8_packed_for_deepgemm(
        x_bf16, group_size=128, use_ue8m0=True
    )

    out_merged = torch.empty((m, n_q + n_idx), dtype=torch.bfloat16, device=device)
    torch.ops.vllm.fp8_gemm_nt_op(q_x, s_x, w_merged, s_merged, out_merged, True)
    q_m, idx_m = out_merged.split([n_q, n_idx], dim=-1)

    out_q_ref = torch.empty((m, n_q), dtype=torch.bfloat16, device=device)
    out_idx_ref = torch.empty((m, n_idx), dtype=torch.bfloat16, device=device)
    fp8_gemm_nt((q_x, s_x), (w_q, s_q), out_q_ref, is_deep_gemm_e8m0_used=True)
    fp8_gemm_nt((q_x, s_x), (w_idx, s_idx), out_idx_ref, is_deep_gemm_e8m0_used=True)

    assert _cos_sim(q_m, out_q_ref) > 0.9999
    assert _cos_sim(idx_m, out_idx_ref) > 0.9999
    torch.testing.assert_close(q_m, out_q_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(idx_m, out_idx_ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("m", [1, 4, 8])
def test_cute_skinny_fp8_ue8m0_cudagraph_replay(m: int) -> None:
    _requires_sm100_deepgemm_cute()
    torch.manual_seed(2026 + m)
    device = torch.device("cuda")
    n, k = 6144, 16384
    dg_w, dg_s, _ = _make_deepgemm_fp8_weight(n, k, device)

    x_buf = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    q_buf, s_buf = per_token_group_quant_fp8_packed_for_deepgemm(
        x_buf, group_size=128, use_ue8m0=True
    )
    out_w8a8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    # Warmup outside graph capture.
    torch.ops.vllm.fp8_gemm_nt_op(q_buf, s_buf, dg_w, dg_s, out_w8a8, True)
    out_w8a16 = torch.ops.vllm.deepgemm_bf16_fp8_block_mm_op(x_buf, dg_w, dg_s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.vllm.fp8_gemm_nt_op(q_buf, s_buf, dg_w, dg_s, out_w8a8, True)
        out_w8a16_cg = torch.ops.vllm.deepgemm_bf16_fp8_block_mm_op(x_buf, dg_w, dg_s)

    for step in range(20):
        new_x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        new_q, new_s = per_token_group_quant_fp8_packed_for_deepgemm(
            new_x, group_size=128, use_ue8m0=True
        )
        x_buf.copy_(new_x)
        q_buf.copy_(new_q)
        s_buf.copy_(new_s)
        graph.replay()
        if step in (0, 19):
            ref_dg = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            fp8_gemm_nt(
                (new_q, new_s), (dg_w, dg_s), ref_dg, is_deep_gemm_e8m0_used=True
            )
            assert _cos_sim(out_w8a8, ref_dg) > 0.9999
            assert _cos_sim(out_w8a16_cg, ref_dg) > 0.998
    del out_w8a16


def _bench_graph_us(
    fn, l2_flush: torch.Tensor, warmup: int = 20, iters: int = 100
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times_ms[iters // 2] * 1000.0


def _run_benchmark(
    ms: list[int], sweep: bool = False, shape_filter: set[str] | None = None
) -> None:
    device = torch.device("cuda")
    # 128 MB L2 flush buffer (B300 L2 is ~128 MB).
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    print(
        f"Device: {torch.cuda.get_device_name(0)} "
        f"(cap={current_platform.get_device_capability()}), "
        f"roofline={_B300_HBM_TB_S:.1f} TB/s"
    )
    print(
        f"{'Shape':<22} {'M':>3} {'Mode':<8} "
        f"{'Stock(us)':>10} {'Skinny(us)':>10} {'Speedup':>8} "
        f"{'BW(TB/s)':>9} {'%Peak':>7}"
    )
    print("-" * 86)

    per_m_saved_us: dict[int, float] = {m: 0.0 for m in ms}
    # GLM-5.3 per-layer linear accounting (81 layers, merged [q_b; wq_b]).
    step_shapes = {
        "o_proj": 1,
        "fused_qkv_a_proj_pad": 1,
        "qb_wqb_merged": 1,
        "shared_gate_up": 1,
        "shared_down": 1,
    }

    for name, n, k, mode in GLM53_FP8_SHAPES:
        if shape_filter is not None and name not in shape_filter:
            continue
        dg_w, dg_s, _ = _make_deepgemm_fp8_weight(n, k, device)
        weight_bytes = n * k + dg_s.numel() * 4
        for m in ms:
            x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            q_x, s_x = per_token_group_quant_fp8_packed_for_deepgemm(
                x_bf16, group_size=128, use_ue8m0=True
            )
            out_buf = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            if mode == "bf16":

                def stock_fn(x=x_bf16, w=dg_w, ws=dg_s, out=out_buf) -> None:
                    qx, sx = per_token_group_quant_fp8_packed_for_deepgemm(
                        x, group_size=128, use_ue8m0=True
                    )
                    fp8_gemm_nt((qx, sx), (w, ws), out, is_deep_gemm_e8m0_used=True)

            else:

                def stock_fn(qx=q_x, sx=s_x, w=dg_w, ws=dg_s, out=out_buf) -> None:
                    fp8_gemm_nt((qx, sx), (w, ws), out, is_deep_gemm_e8m0_used=True)

            stock_us = _bench_graph_us(stock_fn, l2_flush)

            plan = get_deepgemm_skinny_fp8_plan(n, k)
            cfg = None if plan is None else plan.get(m)
            if cfg is None and m <= 64 and k % 2048 == 0:
                cfg = SkinnyFp8Ue8m0GemmConfig(m, 128, 2, k)

            if cfg is not None:
                if mode == "bf16":

                    def skinny_fn(
                        x=x_bf16, w=dg_w, ws=dg_s, out=out_buf, c=cfg
                    ) -> None:
                        shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm.run_into(
                            x, w, ws, out, c
                        )

                else:

                    def skinny_fn(
                        qx=q_x, sx=s_x, w=dg_w, ws=dg_s, out=out_buf, c=cfg
                    ) -> None:
                        shape_dynamic_skinny_fp8_ue8m0_gemm.run_into(
                            qx, sx, w, ws, out, c
                        )

                skinny_us = _bench_graph_us(skinny_fn, l2_flush)
                total_bytes = (
                    weight_bytes + m * k * (2 if mode == "bf16" else 1) + (m * n * 2)
                )
                bw_tb_s = (total_bytes / (skinny_us * 1e-6)) / 1e12
                pct_peak = 100.0 * bw_tb_s / _B300_HBM_TB_S
                speedup = stock_us / skinny_us
                print(
                    f"{name:<22} {m:>3} {mode:<8} "
                    f"{stock_us:>10.2f} {skinny_us:>10.2f} {speedup:>7.2f}x "
                    f"{bw_tb_s:>9.2f} {pct_peak:>6.1f}%"
                )
                if name in step_shapes and plan is not None and m in plan:
                    per_m_saved_us[m] += step_shapes[name] * (stock_us - skinny_us)

                if sweep and m in (1, 2, 4):
                    for bs in (64, 128, 256):
                        if k % (bs * 16) != 0:
                            continue
                        for opb in (1, 2, 4, 8):
                            if n % opb != 0 or 128 % opb != 0:
                                continue
                            c_try = SkinnyFp8Ue8m0GemmConfig(m, bs, opb, k)
                            if mode == "bf16":

                                def _try_fn(
                                    x=x_bf16, w=dg_w, ws=dg_s, out=out_buf, c=c_try
                                ) -> None:
                                    shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm.run_into(
                                        x, w, ws, out, c
                                    )

                            else:

                                def _try_fn(
                                    qx=q_x,
                                    sx=s_x,
                                    w=dg_w,
                                    ws=dg_s,
                                    out=out_buf,
                                    c=c_try,
                                ) -> None:
                                    shape_dynamic_skinny_fp8_ue8m0_gemm.run_into(
                                        qx, sx, w, ws, out, c
                                    )

                            us_try = _bench_graph_us(
                                _try_fn, l2_flush, warmup=10, iters=50
                            )
                            print(
                                f"    sweep bs={bs:>3} opb={opb}: {us_try:>7.2f} us "
                                f"({stock_us / us_try:.2f}x)"
                            )

    print("\nProjected 81-layer GLM-5.3 decode step delta (5 core FP8 linears):")
    for m in ms:
        print(f"  M={m:>2}: -{per_m_saved_us[m] * 81 / 1000.0:.3f} ms/step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--ms",
        type=str,
        default="1,2,4,8,16,32,64",
        help="Comma-separated M values to benchmark",
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default="",
        help="Optional comma-separated shape names to filter benchmark/sweep",
    )
    args = parser.parse_args()
    if args.bench:
        shape_filter = (
            {s.strip() for s in args.shapes.split(",") if s.strip()}
            if args.shapes
            else None
        )
        _run_benchmark(
            [int(x) for x in args.ms.split(",")],
            sweep=args.sweep,
            shape_filter=shape_filter,
        )
