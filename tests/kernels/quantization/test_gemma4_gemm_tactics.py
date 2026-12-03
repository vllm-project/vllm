# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 31B GEMM tables on B200: every pinned cute-dsl `mm_fp4` tactic and
every default config of the fused gate_up + GeGLU + NVFP4 kernel gives the
same bits as the choice it replaces."""

import functools

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_device_capability(100):
    pytest.skip("B200 (SM100) tables", allow_module_level=True)

from vllm._custom_ops import scaled_fp4_quant  # noqa: E402
from vllm.model_executor.layers.fusion import (  # noqa: E402
    gelu_nvfp4_gemm_cute_dsl as gate_up_gelu,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (  # noqa: E402
    pad_nvfp4_weight_for_cutlass,
    swizzle_blockscale,
)
from vllm.utils import flashinfer as fi_utils  # noqa: E402
from vllm.utils.math_utils import round_up  # noqa: E402

FP8 = current_platform.fp8_dtype()
X_GS = 448.0 * 6.0 / 5.0
# Gemma 4 31B: hidden 5376, intermediate 21504.
K, D = 5376, 21504


@functools.cache
def _weights(n: int, k: int, interleave: bool = False):
    torch.manual_seed(0)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
    w_gs = (448.0 * 6.0 / w.abs().max().float()).reshape(1)
    w_fp4, w_sf = scaled_fp4_quant(w, w_gs, is_sf_swizzled_layout=False)
    w_sf = w_sf.view(FP8).reshape(n, k // 16)
    if interleave:
        w_fp4, w_sf = gate_up_gelu.interleave_gate_up_nvfp4_weights(w_fp4, w_sf)
    w_fp4, _ = pad_nvfp4_weight_for_cutlass(w_fp4)
    return w_fp4, swizzle_blockscale(w_sf), (1.0 / (X_GS * w_gs)).float()


def _activation(m: int, k: int, scale: float = 1.0):
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * scale
    gs = torch.tensor([X_GS / scale], device="cuda")
    x_fp4, x_sf = scaled_fp4_quant(
        x, gs, is_sf_swizzled_layout=True, backend="flashinfer-cutedsl"
    )
    return x_fp4.reshape(m, -1), x_sf


def _pinned_cases():
    for (n, k), ranges in fi_utils._SM100_PINNED_MM_FP4_TACTICS.items():
        lo = 1
        for max_rows, tactic in ranges:
            if tactic is not None and fi_utils._pinned_mm_fp4_supported():
                for m in sorted({lo, max_rows}):
                    yield pytest.param(n, k, m, id=f"n{n}-k{k}-m{m}")
            lo = max_rows + 1


def _stock_mm_fp4(x_fp4, x_sf, w, w_sf, alpha):
    from flashinfer import mm_fp4

    return mm_fp4(
        x_fp4, w.t(), x_sf, w_sf.t(), alpha, torch.bfloat16, backend="cute-dsl"
    )


@pytest.mark.parametrize("n, k, m", list(_pinned_cases()))
@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
@torch.inference_mode()
def test_pinned_tactic_matches_flashinfer_choice(n, k, m, scale):
    assert fi_utils.pinned_mm_fp4_tactic(m, n, k) is not None
    w, w_sf, alpha = _weights(n, k)
    torch.manual_seed(m)
    x_fp4, x_sf = _activation(m, k, scale)
    scaled_alpha = alpha * scale
    pinned = fi_utils.flashinfer_scaled_fp4_mm(
        x_fp4, w, x_sf, w_sf, scaled_alpha, torch.bfloat16, backend="cute-dsl"
    )
    stock = _stock_mm_fp4(x_fp4, x_sf, w, w_sf, scaled_alpha)
    assert torch.isfinite(stock).all()
    assert torch.equal(pinned.view(torch.int16), stock.view(torch.int16))


@torch.inference_mode()
def test_pinned_tactic_replays_in_a_cuda_graph():
    cases = list(_pinned_cases())
    if not cases:
        pytest.skip("no pinned tactic on this FlashInfer")
    n, k, m = cases[0].values
    w, w_sf, alpha = _weights(n, k)
    x_fp4, x_sf = _activation(m, k)

    def run():
        return fi_utils.flashinfer_scaled_fp4_mm(
            x_fp4, w, x_sf, w_sf, alpha, torch.bfloat16, backend="cute-dsl"
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    new_fp4, new_sf = _activation(m, k)
    x_fp4.copy_(new_fp4)
    x_sf.copy_(new_sf)
    graph.replay()
    stock = _stock_mm_fp4(x_fp4, x_sf, w, w_sf, alpha)
    assert torch.equal(out.view(torch.int16), stock.view(torch.int16))


def _scale_rows(sf: torch.Tensor, m: int) -> torch.Tensor:
    rows, cols = sf.shape
    return (
        sf.view(torch.uint8)
        .reshape(rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, cols)[:m]
    )


@pytest.mark.skipif(
    not gate_up_gelu.is_fused_gate_up_gelu_nvfp4_supported(),
    reason="fused gate_up + GeGLU kernel unavailable",
)
@pytest.mark.parametrize(
    "m",
    sorted(
        {
            1,
            gate_up_gelu._CLUSTER_1X4_MAX_ROWS,
            gate_up_gelu._CLUSTER_1X4_MAX_ROWS + 1,
            256,
            257,
            gate_up_gelu._CLUSTER_1X2_MAX_ROWS,
            gate_up_gelu._CLUSTER_1X2_MAX_ROWS + 1,
        }
    ),
)
@torch.inference_mode()
def test_fused_default_config_matches_previous_config(m):
    w, w_sf, alpha = _weights(2 * D, K, interleave=True)
    down_gs_inv = torch.tensor([448.0 * 6.0 / 8.0], device="cuda")
    torch.manual_seed(m)
    x_fp4, x_sf = _activation(m, K)
    packed, sf = gate_up_gelu.gemm_gelu_tanh_nvfp4_cute_dsl(
        x_fp4, w, x_sf, w_sf, alpha, down_gs_inv
    )
    previous = ((256, 128), (2, 1)) if m >= 256 else ((128, 128), (1, 1))
    ref_packed, ref_sf = gate_up_gelu.gemm_gelu_tanh_nvfp4_cute_dsl(
        x_fp4,
        w,
        x_sf,
        w_sf,
        alpha,
        down_gs_inv,
        mma_tiler_mn=previous[0],
        cluster_shape_mn=previous[1],
    )
    assert torch.equal(packed, ref_packed)
    assert torch.equal(_scale_rows(sf, m), _scale_rows(ref_sf, m))
    assert round_up(m, 128) == sf.shape[0]


@pytest.mark.skipif(
    not gate_up_gelu.is_fused_gate_up_gelu_nvfp4_supported(),
    reason="fused gate_up + GeGLU kernel unavailable",
)
@pytest.mark.parametrize(
    ("m", "cluster"),
    [(16, (1, 4)), (257, (1, 2))],
)
@torch.inference_mode()
def test_fused_cluster_n_guards_non_divisible_two_d(m, cluster):
    """Non-divisible two_d (3 N-tiles) with cluster_n > 1 must not write OOB."""
    two_d, small_k = 384, 512
    w, w_sf, alpha = _weights(two_d, small_k, interleave=True)
    down_gs_inv = torch.tensor([448.0 * 6.0 / 8.0], device="cuda")
    torch.manual_seed(m)
    x_fp4, x_sf = _activation(m, small_k)
    packed, sf = gate_up_gelu.gemm_gelu_tanh_nvfp4_cute_dsl(
        x_fp4,
        w,
        x_sf,
        w_sf,
        alpha,
        down_gs_inv,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=cluster,
    )
    ref_packed, ref_sf = gate_up_gelu.gemm_gelu_tanh_nvfp4_cute_dsl(
        x_fp4,
        w,
        x_sf,
        w_sf,
        alpha,
        down_gs_inv,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
    )
    assert torch.equal(packed, ref_packed)
    assert torch.equal(_scale_rows(sf, m), _scale_rows(ref_sf, m))
