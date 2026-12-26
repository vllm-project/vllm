# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import torch

import vllm.envs as envs
from tests.kernels.quant_utils import native_w8a8_block_matmul
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    w8a8_triton_block_scaled_mm,
)
from vllm.platforms import current_platform

pytest.importorskip("torch.cuda")

if not current_platform.is_cuda():
    pytest.skip(
        "FP8 Triton block-scaled GEMM Split-K tests require CUDA",
        allow_module_level=True,
    )
capability = current_platform.get_device_capability()
if capability is None or capability < (8, 9):
    pytest.skip(
        "FP8 Triton block-scaled GEMM requires SM89 or higher",
        allow_module_level=True,
    )

BLOCK_SIZE = [128, 128]


def _make_inputs(
    M: int,
    N: int,
    K: int,
    *,
    block_size: list[int] = BLOCK_SIZE,
    seed: int = 0,
    ndim_3d: bool = False,
):
    torch.manual_seed(seed)
    fp8_dtype = current_platform.fp8_dtype()
    fp8_info = torch.finfo(fp8_dtype)
    A_fp32 = (
        (torch.rand(M, K, device="cuda", dtype=torch.float32) - 0.5) * 2 * fp8_info.max
    )
    A_fp8 = A_fp32.clamp(min=fp8_info.min, max=fp8_info.max).to(fp8_dtype)
    B_fp32 = (
        (torch.rand(N, K, device="cuda", dtype=torch.float32) - 0.5) * 2 * fp8_info.max
    )
    B_fp8 = B_fp32.clamp(min=fp8_info.min, max=fp8_info.max).to(fp8_dtype)
    bn, bk = block_size
    n_tiles = (N + bn - 1) // bn
    k_tiles = (K + bk - 1) // bk
    As = torch.rand(M, k_tiles, device="cuda", dtype=torch.float32) * 1e-2
    Bs = torch.rand(n_tiles, k_tiles, device="cuda", dtype=torch.float32) * 1e-2
    if ndim_3d:
        assert M % 2 == 0
        A_fp8 = A_fp8.view(2, M // 2, K)
        As = As.view(2, M // 2, k_tiles)
    return A_fp8, B_fp8, As, Bs


@pytest.mark.parametrize("M", [1, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize(
    "N,K",
    [
        (4096, 4096),
        (6144, 4096),
        (24576, 4096),
        (4096, 12288),
        (576, 3884),  # non-divisible N and K (EVEN_K=False)
    ],
)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_w8a8_triton_block_scaled_mm_splitk_swapab_accuracy(M, N, K, out_dtype):
    A, B, As, Bs = _make_inputs(M, N, K, seed=M + N)
    ref = native_w8a8_block_matmul(A, B, As, Bs, BLOCK_SIZE, out_dtype)
    with mock.patch.object(fp8_utils, "get_w8a8_block_fp8_configs", return_value=None):
        out = w8a8_triton_block_scaled_mm(A, B, As, Bs, BLOCK_SIZE, out_dtype)
    rel_diff = torch.mean(torch.abs(out.float() - ref.float())) / torch.mean(
        torch.abs(ref.float())
    )
    assert rel_diff < 1e-3, f"rel_diff={rel_diff} for ({M},{N},{K}) {out_dtype}"


@pytest.mark.parametrize("split_k", [2, 4, 8])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_w8a8_triton_block_scaled_mm_explicit_splitk_swapab(
    split_k, swap_ab, out_dtype
):
    """Force Split-K + SWAP_AB via config so coverage does not depend on SM count."""
    A, B, As, Bs = _make_inputs(8, 4096, 4096, seed=split_k + int(swap_ab))
    ref = native_w8a8_block_matmul(A, B, As, Bs, BLOCK_SIZE, out_dtype)
    explicit_cfg = {
        8: {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "SWAP_AB": swap_ab,
            "SPLIT_K": split_k,
            "num_warps": 4,
            "num_stages": 3,
        }
    }
    with mock.patch.object(
        fp8_utils, "get_w8a8_block_fp8_configs", return_value=explicit_cfg
    ):
        out = w8a8_triton_block_scaled_mm(A, B, As, Bs, BLOCK_SIZE, out_dtype)
    rel_diff = torch.mean(torch.abs(out.float() - ref.float())) / torch.mean(
        torch.abs(ref.float())
    )
    assert rel_diff < 1e-3, f"rel_diff={rel_diff} for split_k={split_k}"


@torch.inference_mode()
def test_w8a8_triton_block_scaled_mm_3d_and_cudagraph():
    split_k_cfg = {
        4: {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "SWAP_AB": True,
            "SPLIT_K": 4,
            "num_warps": 4,
            "num_stages": 3,
        }
    }
    # 3D input (B, S, K) with explicit Split-K path (SM-count independent)
    A, B, As, Bs = _make_inputs(8, 4096, 12288, seed=7, ndim_3d=True)
    ref = native_w8a8_block_matmul(
        A.reshape(-1, 12288), B, As.reshape(-1, 96), Bs, BLOCK_SIZE, torch.bfloat16
    ).view(2, 4, 4096)
    with mock.patch.object(
        fp8_utils, "get_w8a8_block_fp8_configs", return_value=split_k_cfg
    ):
        out = w8a8_triton_block_scaled_mm(A, B, As, Bs, BLOCK_SIZE, torch.bfloat16)
    assert out.shape == (2, 4, 4096)
    rel_diff = torch.mean(torch.abs(out.float() - ref.float())) / torch.mean(
        torch.abs(ref.float())
    )
    assert rel_diff < 1e-3

    # CUDA Graph capture & replay on explicit Split-K + SWAP_AB config
    A2, B2, As2, Bs2 = _make_inputs(4, 4096, 12288, seed=9)
    with mock.patch.object(
        fp8_utils, "get_w8a8_block_fp8_configs", return_value=split_k_cfg
    ):
        eager = w8a8_triton_block_scaled_mm(
            A2, B2, As2, Bs2, BLOCK_SIZE, torch.bfloat16
        )
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = w8a8_triton_block_scaled_mm(
                A2, B2, As2, Bs2, BLOCK_SIZE, torch.bfloat16
            )
        g.replay()
        torch.accelerator.synchronize()
    torch.testing.assert_close(captured, eager, rtol=1e-2, atol=1e-2)


@torch.inference_mode()
def test_w8a8_triton_block_scaled_mm_batch_invariant_and_1d_compat():
    A, B, As, Bs = _make_inputs(16, 4096, 12288, seed=13)
    with mock.patch.object(envs, "VLLM_BATCH_INVARIANT", True):
        out_full = w8a8_triton_block_scaled_mm(A, B, As, Bs, BLOCK_SIZE, torch.bfloat16)
        out_one = w8a8_triton_block_scaled_mm(
            A[:1], B, As[:1], Bs, BLOCK_SIZE, torch.bfloat16
        )
    torch.testing.assert_close(out_one, out_full[:1], rtol=0, atol=0)

    # Backward-compatible 1D-grid direct kernel call (without EVEN_K/SWAP_AB/SPLIT_K)
    C = torch.empty((16, 4096), device="cuda", dtype=torch.bfloat16)
    grid = (1 * (4096 // 128),)
    _w8a8_triton_block_scaled_mm[grid](
        A,
        B,
        C,
        As,
        Bs,
        16,
        4096,
        12288,
        128,
        128,
        A.stride(0),
        A.stride(1),
        B.stride(1),
        B.stride(0),
        C.stride(0),
        C.stride(1),
        As.stride(0),
        As.stride(1),
        Bs.stride(1),
        Bs.stride(0),
        BLOCK_SIZE_M=64,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=128,
        GROUP_SIZE_M=32,
        A_LARGE=False,
        B_LARGE=False,
        C_LARGE=False,
        num_warps=4,
        num_stages=2,
    )
    torch.testing.assert_close(C, out_full, rtol=0, atol=0)
