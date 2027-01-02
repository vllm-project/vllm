# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for batched 3D and direct row-major Marlin weight repacking."""

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _repack_marlin_experts,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    _repack_fp8_marlin_experts,
)
from vllm.platforms import current_platform

if current_platform.is_rocm() or not current_platform.is_cuda():
    pytest.skip(
        "Marlin repack tests require a CUDA GPU.",
        allow_module_level=True,
    )

pytestmark = pytest.mark.skipif(
    not current_platform.has_device_capability(75),
    reason="Marlin repack requires SM75+ CUDA GPU.",
)


@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("size_k", [16, 32, 48, 64, 80, 128, 256])
@pytest.mark.parametrize("size_n", [64, 128, 320])
def test_gptq_marlin_repack_2d_row_major_matches_kmajor(
    num_bits: int, size_k: int, size_n: int
):
    pack_factor = 32 // num_bits
    torch.manual_seed(0)
    w_km = torch.randint(
        -(2**31),
        2**31 - 1,
        (size_k // pack_factor, size_n),
        dtype=torch.int32,
        device="cuda",
    )
    w_rm_view = w_km.T.contiguous().T

    ref = ops.gptq_marlin_repack(w_km, size_k, size_n, num_bits)
    actual = ops.gptq_marlin_repack(w_rm_view, size_k, size_n, num_bits)
    assert torch.equal(actual, ref)


@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("num_experts", [1, 7, 32])
@pytest.mark.parametrize(("size_k", "size_n"), [(48, 64), (128, 128), (256, 320)])
def test_gptq_marlin_repack_3d_batched_matches_per_expert(
    num_bits: int, num_experts: int, size_k: int, size_n: int
):
    pack_factor = 32 // num_bits
    torch.manual_seed(1)
    w_km = torch.randint(
        -(2**31),
        2**31 - 1,
        (num_experts, size_k // pack_factor, size_n),
        dtype=torch.int32,
        device="cuda",
    )
    ref = torch.stack(
        [
            ops.gptq_marlin_repack(w_km[i], size_k, size_n, num_bits)
            for i in range(num_experts)
        ],
        dim=0,
    )

    out_km = ops.gptq_marlin_moe_repack(w_km, size_k, size_n, num_bits)
    assert torch.equal(out_km, ref)

    w_rm_view = w_km.transpose(-2, -1).contiguous().transpose(-2, -1)
    out_rm = ops.gptq_marlin_repack(w_rm_view, size_k, size_n, num_bits)
    assert torch.equal(out_rm, ref)


@pytest.mark.parametrize("num_bits", [4, 8])
def test_gptq_marlin_repack_row_major_unaligned_pointer(num_bits: int):
    """Verify generic fallback when row-major base pointer is not 16B-aligned."""
    pack_factor = 32 // num_bits
    size_k, size_n = 128, 64
    k_packed = size_k // pack_factor
    buf = torch.randint(
        -(2**31),
        2**31 - 1,
        (size_n * k_packed + 1,),
        dtype=torch.int32,
        device="cuda",
    )
    w_unaligned = buf[1:].view(size_n, k_packed).T
    ref = ops.gptq_marlin_repack(w_unaligned.contiguous(), size_k, size_n, num_bits)
    actual = ops.gptq_marlin_repack(w_unaligned, size_k, size_n, num_bits)
    assert torch.equal(actual, ref)


@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("num_experts", [1, 5, 16])
@pytest.mark.parametrize(("size_k", "size_n"), [(64, 64), (128, 128), (256, 256)])
def test_awq_marlin_repack_3d_batched_matches_per_expert(
    num_bits: int, num_experts: int, size_k: int, size_n: int
):
    pack_factor = 32 // num_bits
    torch.manual_seed(2)
    w = torch.randint(
        -(2**31),
        2**31 - 1,
        (num_experts, size_k, size_n // pack_factor),
        dtype=torch.int32,
        device="cuda",
    )
    ref = torch.stack(
        [
            ops.awq_marlin_repack(w[i], size_k, size_n, num_bits)
            for i in range(num_experts)
        ],
        dim=0,
    )
    actual = ops.awq_marlin_moe_repack(w, size_k, size_n, num_bits)
    assert torch.equal(actual, ref)


@pytest.mark.parametrize("num_bits", [4, 8])
def test_batched_marlin_repack_zero_experts(num_bits: int):
    pack_factor = 32 // num_bits
    size_k, size_n = 128, 64
    expected_shape = (0, size_k // 16, size_n * 16 // pack_factor)

    w_km = torch.empty(
        (0, size_k // pack_factor, size_n), dtype=torch.int32, device="cuda"
    )
    assert (
        ops.gptq_marlin_moe_repack(w_km, size_k, size_n, num_bits).shape
        == expected_shape
    )

    w_rm = torch.empty(
        (0, size_n, size_k // pack_factor), dtype=torch.int32, device="cuda"
    ).transpose(-2, -1)
    assert (
        ops.gptq_marlin_repack(w_rm, size_k, size_n, num_bits).shape == expected_shape
    )

    w_awq = torch.empty(
        (0, size_k, size_n // pack_factor), dtype=torch.int32, device="cuda"
    )
    assert (
        ops.awq_marlin_moe_repack(w_awq, size_k, size_n, num_bits).shape
        == expected_shape
    )


def test_gptq_marlin_repack_rejects_invalid_strides_and_dims():
    w = torch.zeros((32, 128), dtype=torch.int32, device="cuda")
    # Non-contiguous, non-transposed-contiguous stride
    with pytest.raises(RuntimeError, match="contiguous or transposed-contiguous"):
        ops.gptq_marlin_repack(w[:, ::2], 256, 64, 4)

    # 1D tensor rejected
    with pytest.raises(RuntimeError, match="2D or 3D"):
        ops.gptq_marlin_repack(
            torch.zeros((16,), dtype=torch.int32, device="cuda"), 128, 64, 4
        )


@pytest.mark.parametrize("num_bits", [4, 8])
def test_marlin_repack_opcheck_2d_3d_and_row_major(num_bits: int):
    pack_factor = 32 // num_bits
    size_k, size_n = 128, 64
    w_2d = torch.randint(
        -(2**31),
        2**31 - 1,
        (size_k // pack_factor, size_n),
        dtype=torch.int32,
        device="cuda",
    )
    w_3d = torch.randint(
        -(2**31),
        2**31 - 1,
        (4, size_k // pack_factor, size_n),
        dtype=torch.int32,
        device="cuda",
    )
    for tensor in (
        w_2d,
        w_2d.T.contiguous().T,
        w_3d,
        w_3d.transpose(-2, -1).contiguous().transpose(-2, -1),
    ):
        opcheck(torch.ops._C.gptq_marlin_repack, (tensor, size_k, size_n, num_bits))

    awq_3d = torch.randint(
        -(2**31),
        2**31 - 1,
        (4, size_k, size_n // pack_factor),
        dtype=torch.int32,
        device="cuda",
    )
    opcheck(torch.ops._C.awq_marlin_repack, (awq_3d, size_k, size_n, num_bits))


def test_fp4_and_fp8_moe_helpers_match_per_expert_and_bound_memory():
    e, n, k = 32, 256, 512
    torch.manual_seed(3)

    w_fp4 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
    ref_fp4 = torch.stack(
        [
            ops.gptq_marlin_repack(w_fp4[i].view(torch.int32).T.contiguous(), k, n, 4)
            for i in range(e)
        ],
        dim=0,
    )
    actual_fp4 = _repack_marlin_experts(w_fp4, n, k)
    assert torch.equal(actual_fp4, ref_fp4)

    w_fp8 = torch.randint(0, 127, (e, n, k), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    ref_fp8 = torch.stack(
        [
            ops.gptq_marlin_repack(w_fp8[i].view(torch.int32).T.contiguous(), k, n, 8)
            for i in range(e)
        ],
        dim=0,
    )
    device = torch.device("cuda")
    torch.accelerator.synchronize(device)
    torch.accelerator.reset_peak_memory_stats(device)
    base = torch.accelerator.memory_allocated(device)
    actual_fp8 = _repack_fp8_marlin_experts(w_fp8, n, k)
    torch.accelerator.synchronize(device)
    peak_extra = torch.accelerator.max_memory_allocated(device) - base

    assert torch.equal(actual_fp8, ref_fp8)
    # Single output allocation only (no transpose buffer, no 2x list+cat spike).
    out_bytes = actual_fp8.numel() * actual_fp8.element_size()
    assert peak_extra <= out_bytes + (1 << 20)
