# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for torch.ops.vllm.quack_gemm_swiglu: numerics against an
FP32 reference at every M bucket (including odd sizes), CUDA-graph capture,
and no runtime autotuning or recompilation for a new M."""

import pytest
import torch

from vllm.model_executor.layers.quack_swiglu import quack_swiglu_available

pytestmark = pytest.mark.skipif(
    not quack_swiglu_available(), reason="needs SM100/SM103 and quack-kernels"
)

SHAPES = [(1024, 3072), (4096, 12288)]  # (hidden, intermediate)
MS = [1, 7, 16, 33, 128, 129, 256, 257, 384, 385, 777, 2048]


def _ref_fp32(x, w):
    inter = w.shape[0] // 2
    h = x.float() @ w.float().t()
    return torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("hidden,inter", SHAPES)
@pytest.mark.parametrize("M", MS)
def test_numerics_vs_fp32(hidden, inter, M):
    torch.manual_seed(0)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = _ref_fp32(x, w)
    # The unfused BF16 path (GEMM rounded to BF16, then SiLU-and-mul).
    unfused = torch.empty_like(out)
    torch.ops._C.silu_and_mul(unfused, torch.nn.functional.linear(x, w))
    assert out.shape == (M, inter) and out.dtype == x.dtype
    # Never worse than the unfused path by more than a small margin.
    assert _rel(out, ref) <= 1.1 * _rel(unfused, ref) + 1e-4


@pytest.mark.parametrize("M", [16, 64, 300])
def test_cuda_graph_capture(M):
    x = torch.randn(M, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    eager = torch.ops.vllm.quack_gemm_swiglu(x, w)  # compiles outside capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    g.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)


def test_new_m_does_not_tune_or_recompile(monkeypatch):
    import cutlass.cute as cute

    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    for m in (64, 200, 300, 1000):  # one per bucket: compiles at most 4 kernels
        torch.ops.vllm.quack_gemm_swiglu(
            torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16), w
        )
    torch.accelerator.synchronize()

    compiles = []
    real_compile = cute.compile

    def counting_compile(*args, **kwargs):
        compiles.append(1)
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(cute, "compile", counting_compile)
    # Turn QuACK's disk cache off: a new key loaded from a .o on disk would
    # not go through cute.compile and would hide a recompile.
    import quack.cache

    monkeypatch.setattr(quack.cache, "CACHE_ENABLED", False)
    for m in (65, 201, 333, 1501, 4097):  # new row counts, same buckets
        x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
        torch.ops.vllm.quack_gemm_swiglu(x, w)
    torch.accelerator.synchronize()
    assert not compiles, f"{len(compiles)} QuACK compile(s) for a new row count"


def test_bucket_config_object_is_stable():
    # QuACK caches launches for a pinned config by id(config).
    from vllm.model_executor.layers.quack_swiglu import _bucket_config

    assert _bucket_config(200) is _bucket_config(250)
    assert _bucket_config(1000) is _bucket_config(5000)
    assert _bucket_config(16) is not _bucket_config(1000)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp16_and_bf16(dtype):
    torch.manual_seed(0)
    x = torch.randn(300, 1024, device="cuda", dtype=dtype)
    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=dtype) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    assert out.dtype == dtype
    assert _rel(out, _ref_fp32(x, w)) < 1e-2


@pytest.mark.parametrize("case", ["misaligned", "non_contiguous", "k_not_16"])
def test_unsupported_shapes_fall_back(case):
    torch.manual_seed(0)
    K = 1000 if case == "k_not_16" else 1024
    w = torch.randn(2 * 3072, K, device="cuda", dtype=torch.bfloat16) * 0.02
    if case == "misaligned":
        x = torch.randn(64 * K + 1, device="cuda", dtype=torch.bfloat16)[1:]
        x = x.view(64, K)
    elif case == "non_contiguous":
        x = torch.randn(K, 64, device="cuda", dtype=torch.bfloat16).t()
    else:
        x = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = torch.empty_like(out)
    torch.ops._C.silu_and_mul(ref, torch.nn.functional.linear(x, w))
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_falls_back_when_quack_is_unavailable(monkeypatch):
    # A graph from the compile cache can call the op after QuACK is removed.
    import sys

    import vllm.model_executor.layers.quack_swiglu as mod

    monkeypatch.setattr(mod, "quack_swiglu_available", lambda: False)
    monkeypatch.setitem(sys.modules, "quack.gemm_interface", None)
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = torch.empty_like(out)
    torch.ops._C.silu_and_mul(ref, torch.nn.functional.linear(x, w))
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
