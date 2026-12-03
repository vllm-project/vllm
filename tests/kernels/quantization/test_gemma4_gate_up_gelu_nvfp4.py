# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gemma4_gate_up_gelu_nvfp4 at small row counts, where it runs the unfused
gate_up GEMM + GeGLU + NVFP4 pair on the fused kernel's interleaved weights."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_device_capability_family(100):
    pytest.skip("SM100 CuTe DSL kernels", allow_module_level=True)

from vllm._custom_ops import scaled_fp4_quant  # noqa: E402
from vllm.model_executor.layers.fusion import (  # noqa: E402
    gelu_nvfp4_gemm_cute_dsl as gate_up_gelu,
)
from vllm.model_executor.layers.fusion import (  # noqa: E402
    gelu_tanh_nvfp4_quant as gelu_quant,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (  # noqa: E402
    pad_nvfp4_weight_for_cutlass,
    swizzle_blockscale,
)
from vllm.utils.math_utils import round_up  # noqa: E402

if not gate_up_gelu.is_fused_gate_up_gelu_nvfp4_supported():
    pytest.skip("fused gate_up + GeGLU kernel unavailable", allow_module_level=True)

# Gemma 4 31B: hidden 5376, intermediate 21504.
K, D = 5376, 21504
LIMIT = gate_up_gelu._UNFUSED_MAX_ROWS
FP8 = current_platform.fp8_dtype()
X_GS = 448.0 * 6.0 / 5.0


@pytest.fixture(scope="module")
def weights():
    torch.manual_seed(0)
    w = torch.randn(2 * D, K, dtype=torch.bfloat16, device="cuda") * 0.02
    w_gs = (448.0 * 6.0 / w.abs().max().float()).reshape(1)
    w_fp4, w_sf = scaled_fp4_quant(w, w_gs, is_sf_swizzled_layout=False)
    w_sf = w_sf.view(FP8).reshape(2 * D, K // 16)
    w_fp4, w_sf = gate_up_gelu.interleave_gate_up_nvfp4_weights(w_fp4, w_sf)
    w_fp4, _ = pad_nvfp4_weight_for_cutlass(w_fp4)
    alpha = (1.0 / (X_GS * w_gs)).float()
    down_gs_inv = torch.tensor([448.0 * 6.0 / 8.0], device="cuda")
    return w_fp4, swizzle_blockscale(w_sf), alpha, down_gs_inv


def _activation(m: int):
    x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    gs = torch.tensor([X_GS], device="cuda")
    x_fp4, x_sf = scaled_fp4_quant(
        x, gs, is_sf_swizzled_layout=True, backend="flashinfer-cutedsl"
    )
    return x_fp4.reshape(m, -1), x_sf


def _run_op(x_fp4, x_sf, weights):
    m = x_fp4.shape[0]
    packed = torch.empty((m, D // 2), dtype=torch.uint8, device="cuda")
    sf = torch.empty((round_up(m, 128), D // 16), dtype=FP8, device="cuda")
    torch.ops.vllm.gemma4_gate_up_gelu_nvfp4(packed, sf, x_fp4, x_sf, *weights)
    return packed, sf


def _scale_rows(sf: torch.Tensor, m: int) -> torch.Tensor:
    rows, cols = sf.shape
    return (
        sf.view(torch.uint8)
        .reshape(rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, cols)[:m]
    )


@pytest.mark.parametrize("m", [1, 16, LIMIT])
@torch.inference_mode()
def test_small_rows_match_the_fused_kernel(weights, m):
    torch.manual_seed(m)
    x_fp4, x_sf = _activation(m)
    packed, sf = _run_op(x_fp4, x_sf, weights)
    ref_packed, ref_sf = gate_up_gelu.gemm_gelu_tanh_nvfp4_cute_dsl(
        x_fp4, weights[0], x_sf, weights[1], weights[2], weights[3]
    )
    # Both round gate and up to BF16 before the GeGLU; only the GEMM's fp32
    # accumulation order can differ.
    assert (packed == ref_packed).float().mean().item() > 0.999
    scales = _scale_rows(sf, m) == _scale_rows(ref_sf, m)
    assert scales.float().mean().item() > 0.999


@pytest.mark.parametrize("backend", ["cuda", "triton"])
@torch.inference_mode()
def test_interleaved_gelu_matches_stacked(monkeypatch, backend):
    cuda_calls = 0
    if backend == "triton":
        monkeypatch.setattr(gelu_quant, "_load_cuda_launcher", lambda: None)
    else:
        launcher = gelu_quant._load_cuda_launcher()
        if launcher is None:
            pytest.skip("SM100 CUDA GeGLU+NVFP4 launcher unavailable")

        def spy(*args):
            nonlocal cuda_calls
            cuda_calls += 1
            return launcher(*args)

        monkeypatch.setattr(gelu_quant, "_load_cuda_launcher", lambda: spy)
    torch.manual_seed(1)
    m = 24
    stacked = torch.randn(m, 2 * D, dtype=torch.bfloat16, device="cuda") * 3
    interleaved = (
        stacked.view(m, 2, D // 16, 16).transpose(1, 2).reshape(m, 2 * D).contiguous()
    )
    gs = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    outs = []
    for x, flag in ((stacked, False), (interleaved, True)):
        packed = torch.empty((m, D // 2), dtype=torch.uint8, device="cuda")
        sf = torch.empty((128, D // 16), dtype=FP8, device="cuda")
        torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant(packed, sf, x, gs, flag)
        outs.append((packed, sf.view(torch.uint8)))
    if backend == "cuda":
        assert cuda_calls == 2
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


@torch.inference_mode()
def test_compiled_op_follows_the_runtime_row_count(weights):
    """One dynamic-shape graph serves both paths, with no recompile or guard."""
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(
        lambda a, b: _run_op(a, b, weights),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for m in (2 * LIMIT, LIMIT, 2, 200):
        x_fp4, x_sf = _activation(m)
        packed, sf = compiled(x_fp4, x_sf)
        ref_packed, ref_sf = _run_op(x_fp4, x_sf, weights)
        assert torch.equal(packed, ref_packed), m
        assert torch.equal(_scale_rows(sf, m), _scale_rows(ref_sf, m)), m
    assert counter.frame_count == 1


@torch.inference_mode()
def test_unfused_rows_replay_in_a_cuda_graph(weights):
    m = min(16, LIMIT)
    x_fp4, x_sf = _activation(m)
    _run_op(x_fp4, x_sf, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed, sf = _run_op(x_fp4, x_sf, weights)
    new_fp4, new_sf = _activation(m)
    x_fp4.copy_(new_fp4)
    x_sf.copy_(new_sf)
    graph.replay()
    ref_packed, ref_sf = _run_op(x_fp4, x_sf, weights)
    assert torch.equal(packed, ref_packed)
    assert torch.equal(_scale_rows(sf, m), _scale_rows(ref_sf, m))
