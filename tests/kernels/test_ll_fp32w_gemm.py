# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for cuteDSL low-latency GEMM with fp32 weights."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="CUDA required"
)


@pytest.fixture(autouse=True, scope="module")
def _require_sm90_and_cutedsl():
    if not current_platform.has_device_capability(90):
        pytest.skip("Requires SM90+ (Hopper/Blackwell)")
    from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
        is_available,
    )

    if not is_available():
        pytest.skip("cuteDSL (CUTLASS Python) not installed")


def _ref(a, b):
    return torch.mm(a.float(), b.float().T)


def _assert_close(out, ref, *, min_cos_sim=0.99, context=""):
    assert out.device.type == "cuda", f"{context}: not on CUDA"
    assert torch.isfinite(out).all(), f"{context}: NaN/Inf"
    cos = F.cosine_similarity(
        out.reshape(-1).float(), ref.reshape(-1).float(), dim=0
    ).item()
    assert cos > min_cos_sim, (
        f"{context}: cos_sim {cos:.6f} < {min_cos_sim} "
        f"(abs_err={(out.float() - ref.float()).abs().max().item():.2e})"
    )


def _gemm(a, b, output_dtype=torch.float32):
    from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import (
        LL_FP32W_GEMM_KERNEL,
    )

    return LL_FP32W_GEMM_KERNEL(a, b, output_dtype)


SHAPES = [
    (256, 3072, "MiniMax-M2"),
    (256, 7168, "DSV3-sized"),
    (128, 5120, "DeepSeek-V2"),
    (64, 2880, "non-aligned-K"),
    (8, 4096, "Mixtral"),
]

A_DTYPES = [
    pytest.param(torch.bfloat16, id="bf16"),
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.float32, id="fp32"),
]


# =================================================================
# Correctness: all dtype combos x shapes x M values
# =================================================================


@pytest.mark.parametrize("a_dtype", A_DTYPES)
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("N,K,desc", SHAPES, ids=[s[2] for s in SHAPES])
def test_correctness(M, N, K, desc, a_dtype):
    torch.manual_seed(42)
    a = torch.randn(M, K, device="cuda").to(a_dtype)
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    out = _gemm(a, b)
    assert out.dtype == torch.float32
    assert out.shape == (M, N)
    _assert_close(out, _ref(a, b), context=f"{a_dtype} M={M} {desc}")


# =================================================================
# Small K (k_main=0, only tail/scalar paths)
# =================================================================


@pytest.mark.parametrize("K", [16, 32, 64, 128, 256, 512, 1024, 1536])
def test_small_K(K):
    torch.manual_seed(42)
    a = torch.randn(4, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, K, dtype=torch.float32, device="cuda")
    _assert_close(_gemm(a, b), _ref(a, b), context=f"small_K={K}")


# =================================================================
# K sweep (covers main loop + various tail combinations)
# =================================================================


@pytest.mark.parametrize("K", [2048, 2304, 2880, 3072, 4096, 5120, 7168])
def test_K_sweep(K):
    torch.manual_seed(42)
    a = torch.randn(8, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, K, dtype=torch.float32, device="cuda")
    _assert_close(_gemm(a, b), _ref(a, b), context=f"K={K}")


# =================================================================
# MiniMax-M2 specific shapes
# =================================================================


@pytest.mark.parametrize("M", [1, 4, 8, 16, 32])
def test_minimax_m2(M):
    torch.manual_seed(42)
    a = torch.randn(M, 3072, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(256, 3072, dtype=torch.float32, device="cuda")
    _assert_close(_gemm(a, b), _ref(a, b), context=f"MiniMax-M2 M={M}")


# =================================================================
# Single token (M=1, decode path)
# =================================================================


@pytest.mark.parametrize(
    "N,K",
    [(256, 3072), (256, 7168), (8, 4096)],
    ids=["MiniMax-M2", "DSV3-sized", "Mixtral"],
)
def test_single_token(N, K):
    torch.manual_seed(42)
    a = torch.randn(1, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    out = _gemm(a, b)
    assert out.shape == (1, N)
    _assert_close(out, _ref(a, b), context=f"M=1 {N}x{K}")


# =================================================================
# Arbitrary N
# =================================================================


@pytest.mark.parametrize("N", [1, 3, 16, 64, 256])
def test_arbitrary_N(N):
    torch.manual_seed(42)
    a = torch.randn(4, 3072, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, 3072, dtype=torch.float32, device="cuda")
    out = _gemm(a, b)
    assert out.shape == (4, N)
    _assert_close(out, _ref(a, b), context=f"N={N}")


@pytest.mark.parametrize("M", [9, 17, 24, 31, 32])
@pytest.mark.parametrize("N,K", [(192, 3072), (172, 3072), (191, 5120), (96, 6144)])
def test_pruned_expert_counts(M, N, K):
    """Pruned expert counts take the large-M defaults: two experts per block
    for even N > 128, one for odd N."""
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    out = _gemm(a, b)
    assert out.shape == (M, N)
    _assert_close(out, _ref(a, b), context=f"M={M} {N}x{K}")


# =================================================================
# Numerical robustness
# =================================================================


def test_large_values():
    torch.manual_seed(42)
    a = torch.randn(4, 5120, dtype=torch.bfloat16, device="cuda") * 100
    b = torch.randn(128, 5120, dtype=torch.float32, device="cuda") * 100
    out = _gemm(a, b)
    assert torch.isfinite(out).all()
    _assert_close(out, _ref(a, b), context="large_values")


def test_near_zero():
    torch.manual_seed(42)
    a = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda") * 1e-4
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda") * 1e-4
    out = _gemm(a, b)
    assert torch.isfinite(out).all()
    assert out.abs().max() < 1.0


def test_zeros():
    a = torch.zeros(4, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 2048, dtype=torch.float32, device="cuda")
    assert (_gemm(a, b) == 0).all()


def test_ones():
    a = torch.ones(1, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(32, 4096, dtype=torch.float32, device="cuda")
    _assert_close(_gemm(a, b), _ref(a, b), context="ones")


# =================================================================
# Output dtype
# =================================================================


def test_output_fp32():
    torch.manual_seed(42)
    a = torch.randn(4, 5120, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(128, 5120, dtype=torch.float32, device="cuda")
    assert _gemm(a, b).dtype == torch.float32


# =================================================================
# Determinism
# =================================================================


@pytest.mark.parametrize("M", [1, 4, 8, 16])
@pytest.mark.parametrize("K", [1024, 3072, 7168])
def test_deterministic(M, K):
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, K, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(_gemm(a, b), _gemm(a, b), atol=0, rtol=0)


# =================================================================
# Cross-dtype consistency
# =================================================================


def test_bf16_vs_fp32_activations():
    """bf16 and fp32 activations on same data should roughly agree."""
    torch.manual_seed(42)
    K, N = 4096, 128
    a_bf16 = torch.randn(4, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    out_bf16 = _gemm(a_bf16, b)
    a_fp32 = a_bf16.float()
    out_fp32 = _gemm(a_fp32, b)
    _assert_close(
        out_bf16, out_fp32, min_cos_sim=0.999, context="bf16_vs_fp32_activations"
    )


# =================================================================
# CUDA graph
# =================================================================


@pytest.mark.parametrize(
    "M,K,N", [(4, 3072, 256), (16, 5120, 128)], ids=["MiniMax", "DeepSeek"]
)
def test_cudagraph(M, K, N):
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    _gemm(a, b)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _gemm(a, b)
    for _ in range(5):
        g.replay()
    torch.accelerator.synchronize()
    _assert_close(out, _ref(a, b), context=f"cudagraph M={M} K={K}")


def test_cudagraph_20x_replay():
    torch.manual_seed(42)
    a = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda")
    _gemm(a, b)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _gemm(a, b)
    results = []
    for _ in range(20):
        g.replay()
        torch.accelerator.synchronize()
        results.append(out.clone())
    for i in range(1, len(results)):
        torch.testing.assert_close(
            results[0], results[i], atol=0, rtol=0, msg=f"Replay {i} differs"
        )


def test_cudagraph_input_update():
    torch.manual_seed(42)
    a = torch.randn(4, 5120, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(128, 5120, dtype=torch.float32, device="cuda")
    _gemm(a, b)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _gemm(a, b)
    a.copy_(torch.randn_like(a))
    g.replay()
    torch.accelerator.synchronize()
    _assert_close(out, _ref(a, b), context="cudagraph input update")


# =================================================================
# Negative tests
# =================================================================


def test_invalid_weight_dtype():
    a = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b)


def test_invalid_device_cpu():
    a = torch.randn(4, 4096, dtype=torch.bfloat16)
    b = torch.randn(64, 4096, dtype=torch.float32)
    with pytest.raises(ValueError):
        _gemm(a, b)


def test_invalid_1d_input():
    a = torch.randn(4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b)


def test_invalid_activation_dtype():
    a = torch.ones(4, 4096, dtype=torch.int32, device="cuda")
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b)


def test_invalid_output_dtype():
    a = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b, torch.bfloat16)


def test_invalid_k_mismatch():
    a = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(64, 2048, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b)


def test_invalid_non_contiguous():
    base = torch.randn(4, 8192, dtype=torch.bfloat16, device="cuda")
    a = base[:, ::2]
    b = torch.randn(64, 4096, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):
        _gemm(a, b)


# =================================================================
# GateLinear dispatch integration
# =================================================================


def _make_gate_linear_fp32w(
    monkeypatch,
    *,
    params_dtype,
    out_dtype=torch.float32,
    input_size=2048,
    output_size=64,
):
    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.is_available",
        lambda: False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.is_available",
        lambda: True,
    )

    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    return GateLinear(
        input_size=input_size,
        output_size=output_size,
        bias=False,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
    ).cuda()


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gate_linear_uses_ll_fp32w_for_fp32_weight_fast_path(monkeypatch, x_dtype):
    gate = _make_gate_linear_fp32w(monkeypatch, params_dtype=torch.float32)
    x = torch.randn(4, 2048, dtype=x_dtype, device="cuda")
    calls = []

    def fake_ll_fp32w_gemm(hidden_states, router_weight):
        calls.append((hidden_states, router_weight))
        return torch.full(
            (hidden_states.shape[0], router_weight.shape[0]),
            1.0,
            dtype=torch.float32,
            device=hidden_states.device,
        )

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fake_ll_fp32w_gemm,
    )
    out, bias = gate(x)
    assert bias is None
    assert out.shape == (4, 64)
    assert out.dtype == torch.float32
    assert len(calls) == 1
    assert calls[0][0].data_ptr() == x.data_ptr()
    assert calls[0][1] is gate.weight


PREFERRED_FP32W_GATE_CASES = [
    *((6144, 128, M) for M in range(1, 33)),
    *((6144, 256, M) for M in (1, 8, 12, 14, 16, 20, 22, 25, 27, 32)),
]


@pytest.mark.parametrize(("input_size", "output_size", "M"), PREFERRED_FP32W_GATE_CASES)
def test_gate_linear_uses_ll_fp32w_when_cpp_tier_disabled(
    monkeypatch, input_size, output_size, M
):
    gate = _make_gate_linear_fp32w(
        monkeypatch,
        params_dtype=torch.float32,
        input_size=input_size,
        output_size=output_size,
    )
    gate.allow_fp32_router_gemm = False
    x = torch.randn(M, input_size, dtype=torch.bfloat16, device="cuda")
    calls = []

    def fake_ll_fp32w_gemm(hidden_states, router_weight):
        calls.append((hidden_states, router_weight))
        return torch.full(
            (hidden_states.shape[0], router_weight.shape[0]),
            2.0,
            dtype=torch.float32,
            device=hidden_states.device,
        )

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fake_ll_fp32w_gemm,
    )
    out, _ = gate(x)
    expected_max = (
        gate.SM120_LL_FP32W_MAX_TOKENS
        if current_platform.is_device_capability_family(120)
        else gate.LL_FP32W_MAX_TOKENS
    )
    if expected_max >= M:
        assert len(calls) == 1
        assert calls[0][0].data_ptr() == x.data_ptr()
        assert calls[0][1] is gate.weight
        assert torch.all(out == 2.0)
    else:
        assert calls == []
        assert out.shape == (M, output_size)
        assert out.dtype == torch.float32


@pytest.mark.parametrize("M", [8, 16, 32])
def test_gate_linear_uses_cpp_fp32_router_for_supported_cpp_shape(monkeypatch, M):
    gate = _make_gate_linear_fp32w(
        monkeypatch,
        params_dtype=torch.float32,
        input_size=3072,
        output_size=256,
    )
    x = torch.randn(M, 3072, dtype=torch.bfloat16, device="cuda")
    if not gate.allow_fp32_router_gemm and current_platform.is_device_capability_family(
        120
    ):
        # C++ fp32_router_gemm tier is SM90/SM100-only; SM12x routes through
        # ll_fp32w up to SM120_LL_FP32W_MAX_TOKENS and falls back above it.
        assert gate.allow_ll_fp32w_gemm
        calls = []

        def fake_ll_fp32w_gemm(hidden_states, router_weight):
            calls.append((hidden_states, router_weight))
            return torch.full(
                (hidden_states.shape[0], router_weight.shape[0]),
                3.0,
                dtype=torch.float32,
                device=hidden_states.device,
            )

        monkeypatch.setattr(
            "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
            fake_ll_fp32w_gemm,
        )
        out, _ = gate(x)
        if M <= gate.SM120_LL_FP32W_MAX_TOKENS:
            assert len(calls) == 1
            assert calls[0][0].data_ptr() == x.data_ptr()
            assert calls[0][1] is gate.weight
            assert torch.all(out == 3.0)
        else:
            assert calls == []
            assert out.shape == (M, 256)
            assert out.dtype == torch.float32
        return

    assert gate.allow_fp32_router_gemm

    def fail_ll_fp32w_gemm(hidden_states, router_weight):
        raise AssertionError(
            "ll_fp32w_gemm should not bypass fp32_router_gemm_dispatch"
        )

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fail_ll_fp32w_gemm,
    )
    out, _ = gate(x)
    assert out.shape == (M, 256)
    assert out.dtype == torch.float32


def test_gate_linear_bf16_weight_skips_ll_fp32w(monkeypatch):
    gate = _make_gate_linear_fp32w(monkeypatch, params_dtype=torch.bfloat16)
    assert not gate.allow_ll_fp32w_gemm
    x = torch.randn(4, 2048, dtype=torch.bfloat16, device="cuda")

    def fail_ll_fp32w_gemm(hidden_states, router_weight):
        raise AssertionError("ll_fp32w_gemm should not run for bf16 weights")

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fail_ll_fp32w_gemm,
    )
    out, _ = gate(x)
    assert out.shape == (4, 64)
    assert out.dtype == torch.float32


def test_gate_linear_set_out_dtype_enables_ll_fp32w(monkeypatch):
    gate = _make_gate_linear_fp32w(
        monkeypatch, params_dtype=torch.float32, out_dtype=None
    )
    assert not gate.allow_ll_fp32w_gemm
    gate.set_out_dtype(torch.float32)
    assert gate.allow_ll_fp32w_gemm


def test_gate_linear_non_fp32_out_dtype_disables_ll_fp32w(monkeypatch):
    gate = _make_gate_linear_fp32w(
        monkeypatch, params_dtype=torch.float32, out_dtype=None
    )
    gate.set_out_dtype(torch.bfloat16)
    assert not gate.allow_ll_fp32w_gemm


def test_gate_linear_m_gt_32_skips_ll_fp32w(monkeypatch):
    gate = _make_gate_linear_fp32w(monkeypatch, params_dtype=torch.float32)
    x = torch.randn(33, 2048, dtype=torch.bfloat16, device="cuda")

    def fail_ll_fp32w_gemm(hidden_states, router_weight):
        raise AssertionError("ll_fp32w_gemm should not run for M > 32")

    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
        fail_ll_fp32w_gemm,
    )
    out, _ = gate(x)
    assert out.shape == (33, 64)
    assert out.dtype == torch.float32


def test_gate_linear_ll_fp32w_torch_compile_and_edge_cases(monkeypatch):
    """Unmocked GateLinear works under torch.compile(fullgraph=True) with
    dynamic M, non-contiguous slices, empty batches, and 3D inputs."""
    gate = _make_gate_linear_fp32w(
        monkeypatch, params_dtype=torch.float32, input_size=2048, output_size=64
    )
    gate.allow_fp32_router_gemm = False
    assert gate.allow_ll_fp32w_gemm

    torch.manual_seed(42)
    gate.weight.data.normal_(0.0, 0.02)
    compiled_gate = torch.compile(gate, fullgraph=True, dynamic=True)

    # Trace first with M > 32 (mirrors vLLM profile_run tracing at large M),
    # then run small M to confirm dynamic-M dispatch stays intact.
    for M in (33, 16, 8, 1):
        x = torch.randn(M, 2048, dtype=torch.bfloat16, device="cuda")
        out, _ = compiled_gate(x)
        assert out.dtype == torch.float32
        assert out.shape == (M, 64)
        _assert_close(out, _ref(x, gate.weight), context=f"compiled M={M}")

    # Verify a compiled gate traced at M=33 still dispatches ll_fp32w at M=4.
    calls = []

    def fake_ll_fp32w(hidden_states, router_weight):
        calls.append(hidden_states.shape[0])
        return torch.full(
            (hidden_states.shape[0], router_weight.shape[0]),
            7.0,
            dtype=torch.float32,
            device=hidden_states.device,
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.LL_FP32W_GEMM_KERNEL",
            fake_ll_fp32w,
        )
        out_large, _ = compiled_gate(
            torch.randn(33, 2048, dtype=torch.bfloat16, device="cuda")
        )
        assert out_large.shape == (33, 64)
        assert calls == []
        out_small, _ = compiled_gate(
            torch.randn(4, 2048, dtype=torch.bfloat16, device="cuda")
        )
        assert torch.all(out_small == 7.0)
        assert calls == [4]

    # Empty batch (M=0), non-contiguous slice, and 3D input (eager & compiled).
    x_empty = torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda")
    x_nc = torch.randn(4, 4096, dtype=torch.bfloat16, device="cuda")[:, ::2]
    assert not x_nc.is_contiguous()
    x_3d = torch.randn(2, 3, 2048, dtype=torch.bfloat16, device="cuda")

    for label, mod in (("eager", gate), ("compiled", compiled_gate)):
        out_empty, _ = mod(x_empty)
        assert out_empty.shape == (0, 64)
        assert out_empty.dtype == torch.float32

        out_nc, _ = mod(x_nc)
        _assert_close(out_nc, _ref(x_nc, gate.weight), context=f"{label} non-contig")

        out_3d, _ = mod(x_3d)
        assert out_3d.shape == (2, 3, 64)
        assert out_3d.dtype == torch.float32
        _assert_close(
            out_3d.reshape(-1, 64),
            _ref(x_3d.reshape(-1, 2048), gate.weight),
            context=f"{label} 3D input",
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
