# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused fc1 GEMM + clamped relu2 + NVFP4 quant (fc1_relu2q.py) against the
two kernels it replaces: FlashInfer's CuTe-DSL NVFP4 GEMM (BF16 out), then
resid_quant.relu2_quant. The FP4 bytes and the swizzled scale factors must be
the same, eager and in a CUDA graph. Needs an SM100 GPU. A FlashInfer release
that moves the internals the kernel imports fails at collection here."""

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia import fc1_relu2q
from vllm.platforms import current_platform

N, K = 2048, 4096  # up_proj's output and input widths (synthetic)
MS = (1, 7, 64, 128, 129, 300, 1024)


def _installed() -> bool:
    return (
        torch.cuda.is_available()
        and current_platform.has_device_capability(100)
        and fc1_relu2q.install()
    )


pytestmark = pytest.mark.skipif(not _installed(), reason="needs an SM100 GPU")


def _nvfp4(x: torch.Tensor):
    from vllm import _custom_ops as ops

    gs = (448.0 * 6.0) / x.abs().amax().float().reshape(1)
    q, sf = ops.scaled_fp4_quant(x, gs)
    return q, sf, gs


def _inputs(m: int, seed: int):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(m, K, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(N, K, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    a, a_sf, a_gs = _nvfp4(x)
    wq, w_sf, w_gs = _nvfp4(w)
    alpha = (1.0 / (a_gs * w_gs)).float().reshape(1)
    # down_proj's input global scale: relu2 outputs reach 16**2.
    gs = torch.tensor([448.0 * 6.0 / 256.0], dtype=torch.float32, device=dev)
    return a, wq, a_sf, w_sf, alpha, gs


def _two_kernels(a, w, a_sf, w_sf, alpha, gs):
    from vllm.models.nemotron_shortcut.nvidia.resid_quant import relu2_quant
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    out = flashinfer_scaled_fp4_mm(
        a, w, a_sf, w_sf, alpha, torch.bfloat16, backend="cute-dsl"
    )
    return relu2_quant(out, gs)


def _assert_same(got, ref):
    for g, r in zip(got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype
        bad = (g.view(torch.uint8) != r.view(torch.uint8)).sum().item()
        assert bad == 0, f"{bad} differing bytes"


def test_sm103_relu2_all_bf16_inputs():
    """Check both lanes including subnormals, signed zeros, infinities and NaNs."""
    if not current_platform.is_device_capability(103):
        pytest.skip("SM103 clamped ReLU squared")

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from vllm.models.nemotron_shortcut.nvidia.kernels import (
        nemotron_shortcut_fc1_relu2q_sm100 as fc,
    )

    @cute.kernel
    def check(x, ref, out):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        i = block * 256 + tid
        a, b = x[i], x[65535 - i]
        alpha = cutlass.Float32(1.0)
        _, _, u, v = fc._nemotron_shortcut_relu2_pair(alpha, a, b)
        _, _, y, z = fc._nemotron_shortcut_relu2_pair(alpha, a, b, "sm103")
        ref[i], ref[i + 65536] = u, v
        out[i], out[i + 65536] = y, z

    @cute.jit
    def launch(x, ref, out):
        check(x, ref, out).launch(grid=(256, 1, 1), block=(256, 1, 1))

    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    x = bits.view(torch.bfloat16).float()
    ref = x.new_empty(2 * x.numel())
    out = torch.empty_like(ref)
    launch(from_dlpack(x), from_dlpack(ref), from_dlpack(out))
    assert torch.equal(ref.view(torch.int32), out.view(torch.int32))


def test_fused_equals_two_kernels():
    """The guard for FlashInfer upgrades: the kernel is adapted from FlashInfer
    v0.7.6.post1's dense GEMM, so a release that changes that GEMM shows up
    here as differing bytes."""
    fused = 0
    for m in MS:
        args = _inputs(m, seed=m)
        fused += fc1_relu2q.plan(m, N, K, args[0].device) is not None
        _assert_same(fc1_relu2q.fc1_relu2q(*args), _two_kernels(*args))
    # Some M must take the fused kernel, or the comparison above is vacuous.
    assert fused > 0


def test_graph_equals_eager():
    for m in (7, 300):
        args = _inputs(m, seed=100 + m)
        if fc1_relu2q.plan(m, N, K, args[0].device) is None:
            continue
        eager = fc1_relu2q.fc1_relu2q(*args)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fc1_relu2q.fc1_relu2q(*args)
        graph.replay()
        torch.accelerator.synchronize()
        _assert_same(out, eager)
