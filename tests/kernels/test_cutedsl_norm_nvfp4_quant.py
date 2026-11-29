# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verification & benchmark suite for SM100+ CuTeDSL PDL fused norm+NVFP4 quant.

Run unit + GPU tests with pytest:
    pytest tests/kernels/test_cutedsl_norm_nvfp4_quant.py

Run standalone GPU verification + SM100/SM103 microbenchmark:
    python tests/kernels/test_cutedsl_norm_nvfp4_quant.py
    python tests/kernels/test_cutedsl_norm_nvfp4_quant.py --bench
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.utils.nvfp4_norm_quant import (
    fused_add_rms_norm_nvfp4_quant,
    fused_add_rms_norm_nvfp4_quant_triton,
    should_use_fused_norm_nvfp4,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_norm_quant_cutedsl import (
    _select_launch_config,
    fused_add_rms_norm_nvfp4_quant_cutedsl,
    is_cutedsl_norm_nvfp4_available,
)

_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _dequantize_nvfp4_rowmajor(
    fp4_packed: torch.Tensor,
    fp4_sf: torch.Tensor,
    a1_gscale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize unswizzled row-major NVFP4 ``([M, K//2], [M, K//16])`` to FP32."""
    m, half_k = fp4_packed.shape
    k = half_k * 2
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=fp4_packed.device)
    lo = lut[(fp4_packed & 0x0F).to(torch.int64)]
    hi = lut[((fp4_packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).view(m, k // 16, 16)
    scales = fp4_sf.view(torch.float8_e4m3fn).to(torch.float32)
    inv_gscale = 1.0 / a1_gscale.to(torch.float32).item()
    return (vals * scales[:, :, None] * inv_gscale).view(m, k)


def _is_cutedsl_sm100_available() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 10
        and is_cutedsl_norm_nvfp4_available()
    )


# ---------------------------------------------------------------------------
# CPU-safe unit tests (launch geometry & backend dispatch routing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (16, (32, 1, False)),
        (256, (32, 1, False)),
        (512, (32, 1, True)),
        (768, (64, 1, False)),
        (1024, (64, 1, True)),
        (1536, (96, 1, True)),
        (2048, (128, 1, True)),
        (4096, (256, 1, True)),
        (6144, (384, 1, True)),
        (7168, (448, 1, True)),
        (8192, (512, 1, True)),
        (12288, (256, 3, True)),
        (16384, (256, 4, True)),
    ],
)
def test_launch_config_geometry(k: int, expected: tuple[int, int, bool]):
    """Verify thread/block launch geometry covers every 16-element NVFP4 block."""
    num_threads, blocks_per_thread, exact_fit = _select_launch_config(k)
    assert (num_threads, blocks_per_thread, exact_fit) == expected
    assert num_threads % 32 == 0
    assert num_threads * blocks_per_thread >= k // 16
    if exact_fit:
        assert num_threads * blocks_per_thread == k // 16


def test_backend_dispatch_routing(monkeypatch):
    """Verify CuTeDSL handles all M when enabled/supported and falls back to Triton."""
    import vllm.model_executor.layers.quantization.utils.nvfp4_norm_quant as mod

    calls: list[str] = []

    def _fake_cutedsl(x, residual, weight, eps, a1_gscale):
        calls.append("cutedsl")
        return x, residual, x, x

    def _fake_triton(x, residual, weight, eps, a1_gscale):
        calls.append("triton")
        return x, residual, x, x

    monkeypatch.setattr(mod, "fused_add_rms_norm_nvfp4_quant_cutedsl", _fake_cutedsl)
    monkeypatch.setattr(mod, "fused_add_rms_norm_nvfp4_quant_triton", _fake_triton)

    x_small = torch.empty((16, 64), dtype=torch.bfloat16)
    x_large = torch.empty((1024, 64), dtype=torch.bfloat16)
    w = torch.ones((64,), dtype=torch.bfloat16)
    gs = torch.tensor([1.0], dtype=torch.float32)

    # Case 1: CuTeDSL supported + enabled -> both decode and prefill use CuTeDSL.
    monkeypatch.setattr(mod, "is_cutedsl_norm_nvfp4_supported", lambda *a: True)
    monkeypatch.setattr(mod.envs, "VLLM_FUSED_NORM_NVFP4_CUTEDSL", True)
    assert should_use_fused_norm_nvfp4(x_small, None, w, gs) is True
    assert should_use_fused_norm_nvfp4(x_large, None, w, gs) is True
    fused_add_rms_norm_nvfp4_quant(x_small, None, w, 1e-5, gs)
    fused_add_rms_norm_nvfp4_quant(x_large, None, w, 1e-5, gs)
    assert calls == ["cutedsl", "cutedsl"]

    # Case 2: VLLM_FUSED_NORM_NVFP4_CUTEDSL=0 -> decode gated off, falls back to Triton.
    calls.clear()
    monkeypatch.setattr(mod.envs, "VLLM_FUSED_NORM_NVFP4_CUTEDSL", False)
    assert should_use_fused_norm_nvfp4(x_small, None, w, gs) is False
    assert should_use_fused_norm_nvfp4(x_large, None, w, gs) is True
    fused_add_rms_norm_nvfp4_quant(x_small, None, w, 1e-5, gs)
    assert calls == ["triton"]

    # Case 3: CuTeDSL unsupported -> decode gated off, falls back to Triton.
    calls.clear()
    monkeypatch.setattr(mod.envs, "VLLM_FUSED_NORM_NVFP4_CUTEDSL", True)
    monkeypatch.setattr(mod, "is_cutedsl_norm_nvfp4_supported", lambda *a: False)
    assert should_use_fused_norm_nvfp4(x_small, None, w, gs) is False
    assert should_use_fused_norm_nvfp4(x_large, None, w, gs) is True
    fused_add_rms_norm_nvfp4_quant(x_small, None, w, 1e-5, gs)
    assert calls == ["triton"]


def test_prepare_finalize_consumes_prequant_nvfp4_and_clears(monkeypatch):
    """Verify FlashInferNVLinkOneSided skips quant on matching prequant pointer."""
    import vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_nvlink_one_sided as fi_mod  # noqa: E501

    quant_calls = 0

    def _fail_quant(*args, **kwargs):
        nonlocal quant_calls
        quant_calls += 1
        a = args[0]
        return (
            torch.zeros((a.shape[0], a.shape[1] // 2), dtype=torch.uint8),
            torch.zeros((a.shape[0], a.shape[1] // 16), dtype=torch.uint8),
        )

    monkeypatch.setattr(fi_mod, "moe_kernel_quantize_input", _fail_quant)
    monkeypatch.setattr(fi_mod, "get_local_sizes", lambda: None)

    dispatched_payloads: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def _fake_dispatch(
        hidden_states,
        topk_ids,
        topk_weights,
        *,
        hidden_states_scale=None,
        runtime_max_tokens_per_rank=None,
    ):
        dispatched_payloads.append((hidden_states, hidden_states_scale))
        return SimpleNamespace(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )

    pf = object.__new__(fi_mod.FlashInferNVLinkOneSidedPrepareAndFinalize)
    pf.all2all_manager = SimpleNamespace(
        get_communication=lambda: SimpleNamespace(dispatch=_fake_dispatch)
    )
    pf._prequant_nvfp4_input = None

    m, k = 4, 64
    a1 = torch.randn((m, k), dtype=torch.bfloat16)
    fp4_q = torch.randint(0, 255, (m, k // 2), dtype=torch.uint8)
    fp4_sf = torch.randint(0, 255, (m, k // 16), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    topk_w = torch.ones((m, 2), dtype=torch.float32)
    topk_ids = torch.zeros((m, 2), dtype=torch.int32)
    qcfg = SimpleNamespace(
        quant_dtype="nvfp4",
        a1_gscale=torch.tensor([1.0], dtype=torch.float32),
        per_act_token_quant=False,
        block_shape=None,
        is_scale_swizzled=False,
        mx_alignment=0,
    )

    # Matching data_ptr -> skips moe_kernel_quantize_input and clears stash.
    pf._prequant_nvfp4_input = (a1, fp4_q, fp4_sf)
    pf.prepare(a1, topk_w, topk_ids, 8, None, False, qcfg, defer_input_quant=False)
    assert quant_calls == 0
    assert pf._prequant_nvfp4_input is None
    assert dispatched_payloads[-1][0] is fp4_q
    assert dispatched_payloads[-1][1] is fp4_sf

    # Pointer mismatch -> falls back cleanly to moe_kernel_quantize_input.
    other_a1 = a1.clone()
    pf._prequant_nvfp4_input = (a1, fp4_q, fp4_sf)
    pf.prepare(
        other_a1, topk_w, topk_ids, 8, None, False, qcfg, defer_input_quant=False
    )
    assert quant_calls == 1
    assert pf._prequant_nvfp4_input is None


# ---------------------------------------------------------------------------
# SM100+ / B300 GPU correctness & bit-exactness tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _is_cutedsl_sm100_available(),
    reason="SM100+ CUDA + nvidia-cutlass-dsl required",
)
@pytest.mark.parametrize("m", [0, 1, 4, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("has_residual", [True, False])
def test_cutedsl_bit_exact_glm53_k6144(m: int, has_residual: bool):
    """Verify bit-exact NVFP4 quant + RMSNorm parity at K=6144 (GLM-5.3)."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    k = 6144
    eps = 1e-5
    torch.manual_seed(1000 + m * 2 + int(has_residual))

    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
    residual = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
        if has_residual
        else None
    )
    if m >= 4:
        # Exercise exact-zero row (zero scale guard, no NaN/Inf) and outlier row.
        x[m - 2].zero_()
        if residual is not None:
            residual[m - 2].zero_()
        x[m - 1] *= 100.0
    weight = torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    a1_gscale = torch.tensor([12.5], dtype=torch.float32, device=device)

    got_res = residual.clone() if residual is not None else None
    got_norm, got_res_out, got_fp4, got_sf = fused_add_rms_norm_nvfp4_quant_cutedsl(
        x, got_res, weight, eps, a1_gscale
    )

    assert got_res_out is got_res
    assert got_norm.shape == (m, k) and got_norm.dtype == torch.bfloat16
    assert got_fp4.shape == (m, k // 2) and got_fp4.dtype == torch.uint8
    assert got_sf.shape == (m, k // 16) and got_sf.dtype == torch.float8_e4m3fn
    if m == 0:
        return

    # 1) Quantization of got_norm MUST be 100% bit-exact vs C++ scaled_fp4_quant.
    direct_fp4, direct_sf = ops.scaled_fp4_quant(
        got_norm, a1_gscale, is_sf_swizzled_layout=False
    )
    sf_direct_match = (
        (got_sf.view(torch.uint8) == direct_sf.view(torch.uint8)).float().mean().item()
    )
    fp4_direct_match = (got_fp4 == direct_fp4).float().mean().item()
    assert sf_direct_match == 1.0, (
        f"M={m}, res={has_residual}: direct SF match={sf_direct_match:.6f} != 1.0"
    )
    assert fp4_direct_match == 1.0, (
        f"M={m}, res={has_residual}: direct FP4 match={fp4_direct_match:.6f} != 1.0"
    )

    # 2) End-to-end check vs unfused C++ fused_add_rms_norm/rms_norm + scaled_fp4_quant.
    ref_x = x.clone()
    if has_residual:
        assert residual is not None and got_res is not None
        ref_res = residual.clone()
        ops.fused_add_rms_norm(ref_x, ref_res, weight, eps)
        assert torch.equal(got_res, ref_res)
    else:
        ref_out = torch.empty_like(ref_x)
        ops.rms_norm(ref_out, ref_x, weight, eps)
        ref_x = ref_out
    ref_fp4, ref_sf = ops.scaled_fp4_quant(
        ref_x, a1_gscale, is_sf_swizzled_layout=False
    )

    torch.testing.assert_close(got_norm, ref_x, rtol=1e-2, atol=1e-2)
    got_deq = _dequantize_nvfp4_rowmajor(got_fp4, got_sf, a1_gscale)
    ref_deq = _dequantize_nvfp4_rowmajor(ref_fp4, ref_sf, a1_gscale)
    assert not torch.isnan(got_deq).any() and not torch.isinf(got_deq).any()
    cos = F.cosine_similarity(got_deq.flatten(), ref_deq.flatten(), dim=0).item()
    assert cos > 0.9999, f"M={m}, res={has_residual}: cosine sim={cos:.6f}"
    sf_e2e_match = (
        (got_sf.view(torch.uint8) == ref_sf.view(torch.uint8)).float().mean().item()
    )
    assert sf_e2e_match > 0.99, f"M={m}, res={has_residual}: e2e SF={sf_e2e_match:.4f}"


@pytest.mark.skipif(
    not _is_cutedsl_sm100_available(),
    reason="SM100+ CUDA + nvidia-cutlass-dsl required",
)
@pytest.mark.parametrize("k", [16, 256, 512, 768, 2048, 4096, 7168, 12288])
def test_cutedsl_general_k_shapes(k: int):
    """Verify general K % 16 == 0 shapes (single-warp, tail-masked, multi-block)."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    m = 16
    eps = 1e-5
    torch.manual_seed(77 + k)

    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    res = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    # Test 0-D scalar a1_gscale as well.
    a1_gscale = torch.tensor(9.25, dtype=torch.float32, device=device)

    got_res = res.clone()
    got_norm, _, got_fp4, got_sf = fused_add_rms_norm_nvfp4_quant_cutedsl(
        x, got_res, weight, eps, a1_gscale
    )

    direct_fp4, direct_sf = ops.scaled_fp4_quant(
        got_norm, a1_gscale.view(1), is_sf_swizzled_layout=False
    )
    assert torch.equal(got_sf.view(torch.uint8), direct_sf.view(torch.uint8))
    assert torch.equal(got_fp4, direct_fp4)

    ref_x = x.clone()
    ref_res = res.clone()
    ops.fused_add_rms_norm(ref_x, ref_res, weight, eps)
    assert torch.equal(got_res, ref_res)
    torch.testing.assert_close(got_norm, ref_x, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not _is_cutedsl_sm100_available(),
    reason="SM100+ CUDA + nvidia-cutlass-dsl required",
)
@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_cutedsl_cuda_graph_capture_and_replay(m: int):
    """Verify CuTeDSL PDL kernel captures and replays cleanly in CUDA graphs."""
    device = torch.device("cuda")
    k = 6144
    eps = 1e-5
    torch.manual_seed(2026 + m)

    x_in = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    res_init = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    res_buf = res_init.clone()
    weight = torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    a1_gscale = torch.tensor([8.0], dtype=torch.float32, device=device)

    # Warmup compile before graph capture.
    fused_add_rms_norm_nvfp4_quant(x_in, res_buf, weight, eps, a1_gscale)
    torch.cuda.synchronize()

    res_buf.copy_(res_init)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_norm, _, cg_fp4, cg_sf = fused_add_rms_norm_nvfp4_quant(
            x_in, res_buf, weight, eps, a1_gscale
        )
    torch.cuda.synchronize()

    for step in range(20):
        x_in.normal_(mean=0.0, std=0.15 * (step + 1))
        res_step = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        res_buf.copy_(res_step)
        graph.replay()
        torch.cuda.synchronize()

        ref_res = res_step.clone()
        ref_norm, _, ref_fp4, ref_sf = fused_add_rms_norm_nvfp4_quant_cutedsl(
            x_in, ref_res, weight, eps, a1_gscale
        )
        assert torch.equal(res_buf, ref_res)
        assert torch.equal(cg_norm, ref_norm)
        assert torch.equal(cg_fp4, ref_fp4)
        assert torch.equal(cg_sf.view(torch.uint8), ref_sf.view(torch.uint8))


# ---------------------------------------------------------------------------
# Standalone B300 verification + microbenchmark runner
# ---------------------------------------------------------------------------


def _time_cuda_graph(fn, warmup: int = 20, iters: int = 200, inner_layers: int = 75):
    """Capture ``inner_layers`` calls into a CUDA graph and return µs per layer."""
    for i in range(warmup):
        fn(i % inner_layers)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in range(inner_layers):
            fn(layer)
    torch.cuda.synchronize()

    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    total_ms = start.elapsed_time(end)
    us_per_layer = (total_ms * 1000.0) / (iters * inner_layers)
    return us_per_layer


def _bench() -> None:
    """Microbenchmark CuTeDSL PDL vs Triton vs C++ unfused on B300 (75 layers)."""
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    k = 6144
    eps = 1e-5
    num_layers = 75

    # Distinct per-layer weights & scales matching GLM-5.3's 75 NVFP4 MoE layers.
    weights = [
        torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
        for _ in range(num_layers)
    ]
    gscales = [
        torch.tensor([10.0], dtype=torch.float32, device=device)
        for _ in range(num_layers)
    ]

    print(
        f"=== B300 Fused Add+RMSNorm+NVFP4 Decode Benchmark "
        f"(K={k}, {num_layers} layers in CUDA Graph) ==="
    )
    print(
        f"{'M':>5} | {'C++ unfused':>12} | {'Triton':>10} | "
        f"{'CuTeDSL PDL':>12} | {'vs C++':>7} | {'75L save':>10} | "
        f"{'sf/fp4 bit':>11}"
    )
    print("-" * 86)

    for m in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.05
        res = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.05
        w0, g0 = weights[0], gscales[0]

        # Quick bit-exact check before timing.
        chk_res = res.clone()
        got_norm, _, got_fp4, got_sf = fused_add_rms_norm_nvfp4_quant_cutedsl(
            x, chk_res, w0, eps, g0
        )
        dir_fp4, dir_sf = ops.scaled_fp4_quant(
            got_norm, g0, is_sf_swizzled_layout=False
        )
        sf_eq = (
            (got_sf.view(torch.uint8) == dir_sf.view(torch.uint8)).float().mean().item()
        )
        fp4_eq = (got_fp4 == dir_fp4).float().mean().item()

        # Pre-allocate working buffers so graph timing measures pure kernel time.
        x_cpp = x.clone()
        res_cpp = res.clone()
        res_tri = res.clone()
        res_dsl = res.clone()

        def _run_cpp(layer: int, xc=x_cpp, rc=res_cpp):
            ops.fused_add_rms_norm(xc, rc, weights[layer], eps)
            ops.scaled_fp4_quant(xc, gscales[layer], is_sf_swizzled_layout=False)

        def _run_triton(layer: int, xt=x, rt=res_tri):
            fused_add_rms_norm_nvfp4_quant_triton(
                xt, rt, weights[layer], eps, gscales[layer]
            )

        def _run_cutedsl(layer: int, xd=x, rd=res_dsl):
            fused_add_rms_norm_nvfp4_quant_cutedsl(
                xd, rd, weights[layer], eps, gscales[layer]
            )

        iters = 200 if m <= 1024 else 40
        t_cpp = _time_cuda_graph(_run_cpp, iters=iters, inner_layers=num_layers)
        t_tri = _time_cuda_graph(_run_triton, iters=iters, inner_layers=num_layers)
        t_dsl = _time_cuda_graph(_run_cutedsl, iters=iters, inner_layers=num_layers)
        speedup = t_cpp / t_dsl
        save_ms = (t_cpp - t_dsl) * num_layers / 1000.0
        print(
            f"{m:>5} | {t_cpp:>9.2f} µs | {t_tri:>7.2f} µs | "
            f"{t_dsl:>9.2f} µs | {speedup:>6.2f}x | {save_ms:>+7.3f} ms | "
            f"{sf_eq:.3f}/{fp4_eq:.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run B300 microbenchmark")
    args = parser.parse_args()

    if not _is_cutedsl_sm100_available():
        raise SystemExit("SM100+ CUDA GPU with nvidia-cutlass-dsl required")

    for m in (0, 1, 4, 8, 16, 32, 64, 128, 256, 512):
        for has_res in (True, False):
            test_cutedsl_bit_exact_glm53_k6144(m, has_res)
    for k in (16, 256, 512, 768, 2048, 4096, 7168, 12288):
        test_cutedsl_general_k_shapes(k)
    for m in (1, 4, 16, 64):
        test_cutedsl_cuda_graph_capture_and_replay(m)
    print("All CuTeDSL PDL fused Add+RMSNorm+NVFP4 correctness & CG tests PASSED!")
    if args.bench:
        _bench()
