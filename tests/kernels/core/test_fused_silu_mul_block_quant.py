# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

import vllm._custom_ops as ops
from tests.kernels.utils import opcheck
from tests.utils import large_gpu_test
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_group_quant_int8,
)
from vllm.platforms import current_platform

DTYPES = [torch.float16, torch.bfloat16]
QUANT_DTYPES = [current_platform.fp8_dtype(), torch.int8]
VEC_HIDDEN_SIZES = [1024, 1025, 1027, 1029]
NUM_TOKENS_HIDDEN_SIZES = [
    *[(1, i) for i in [64, *VEC_HIDDEN_SIZES, 2048, 5120]],
    *[(16, i) for i in [64, *VEC_HIDDEN_SIZES, 5120]],
    *[(128, i) for i in [64, *VEC_HIDDEN_SIZES]],
    *[(512, i) for i in [64, 5120]],
]
SCALE_UBS = [False]
GROUP_SIZES = [64, 128]
IS_SCALE_TRANSPOSED = [False, True]
SEEDS = [0]
CUDA_DEVICES = [i for i in range(1 if torch.accelerator.device_count() == 1 else 2)]


def ref_silu_and_mul_per_block_quant(
    x: torch.Tensor,
    quant_dtype: torch.dtype,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation: unfused SiLU+Mul then group quantization."""
    hidden = x.shape[-1] // 2
    gate, up = x.split(hidden, dim=-1)
    silu_out = F.silu(gate) * up

    if quant_dtype == current_platform.fp8_dtype():
        return per_token_group_quant_fp8(
            silu_out, group_size=group_size, use_ue8m0=False
        )
    elif quant_dtype == torch.int8:
        return per_token_group_quant_int8(silu_out, group_size=group_size)
    else:
        raise ValueError(f"Unsupported quant_dtype: {quant_dtype}")


@pytest.mark.parametrize("num_tokens, hidden_size", NUM_TOKENS_HIDDEN_SIZES)
@pytest.mark.parametrize("has_scale_ub", SCALE_UBS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device_idx", CUDA_DEVICES)
@torch.inference_mode()
def test_silu_and_mul_per_block_quant(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    has_scale_ub: bool,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: int,
    is_scale_transposed: bool,
    seed: int,
    device_idx: str,
) -> None:
    """Test SiLU+Mul+Block Quantization kernel correctness."""
    torch.accelerator.set_device_index(device_idx)
    device = f"cuda:{device_idx}"
    torch.random.manual_seed(seed)
    torch.set_default_device(device)

    if hidden_size % group_size != 0:
        return

    if has_scale_ub:
        pytest.skip("Scale upper bound not yet supported")

    scale = 1 / hidden_size
    x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype, device=device) * scale

    # Reference implementation
    ref_out, ref_scales = ref_silu_and_mul_per_block_quant(x, quant_dtype, group_size)

    # Fused kernel implementation
    ops_out, ops_scales = ops.silu_and_mul_per_block_quant(
        x, group_size, quant_dtype, None, is_scale_transposed
    )

    # Check for NaN/Inf
    assert not torch.isnan(ops_out.float()).any(), "Kernel output contains NaN"
    assert not torch.isinf(ops_out.float()).any(), "Kernel output contains Inf"
    assert not torch.isnan(ops_scales).any(), "Kernel scales contain NaN"
    assert not torch.isinf(ops_scales).any(), "Kernel scales contain Inf"

    # Check dtypes
    assert ref_out.dtype == quant_dtype
    assert ops_out.dtype == quant_dtype

    # Check scales match
    torch.testing.assert_close(ref_scales, ops_scales, rtol=1e-5, atol=1e-5)

    # Check output correctness via dequantized values
    ref_scales_expanded = ref_scales.repeat_interleave(group_size, dim=1)
    ops_scales_expanded = ops_scales.repeat_interleave(group_size, dim=1)
    ref_deq = ref_out.to(dtype=torch.float32) * ref_scales_expanded
    ops_deq = ops_out.to(dtype=torch.float32) * ops_scales_expanded
    torch.testing.assert_close(ref_deq, ops_deq, atol=5e-2, rtol=5e-2)

    # opcheck
    output = torch.empty(num_tokens, hidden_size, device=device, dtype=quant_dtype)
    num_groups = hidden_size // group_size
    if is_scale_transposed:
        scales = torch.empty(num_groups, num_tokens, device=device, dtype=torch.float32)
    else:
        scales = torch.empty(num_tokens, num_groups, device=device, dtype=torch.float32)
    opcheck(
        torch.ops._C.silu_and_mul_per_block_quant,
        (output, x, scales, group_size, None, is_scale_transposed),
    )


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("hidden_size", [4096])
@pytest.mark.parametrize("num_tokens", [128])
@pytest.mark.parametrize("group_size", [128])
def test_silu_block_quant_shapes(
    default_vllm_config,
    dtype: torch.dtype,
    hidden_size: int,
    num_tokens: int,
    group_size: int,
):
    """Test that output shapes are correct."""
    torch.set_default_device("cuda")
    x = torch.randn(num_tokens, hidden_size * 2, dtype=dtype, device="cuda")

    # Row-major scales
    out, scales = ops.silu_and_mul_per_block_quant(
        x,
        group_size=group_size,
        quant_dtype=current_platform.fp8_dtype(),
        is_scale_transposed=False,
    )
    assert out.shape == (num_tokens, hidden_size)
    assert scales.shape == (num_tokens, hidden_size // group_size)

    # Column-major scales (logical shape same after .t() in _custom_ops)
    out, scales = ops.silu_and_mul_per_block_quant(
        x,
        group_size=group_size,
        quant_dtype=current_platform.fp8_dtype(),
        is_scale_transposed=True,
    )
    assert out.shape == (num_tokens, hidden_size)
    assert scales.shape == (num_tokens, hidden_size // group_size)


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("batch_size", [1, 16, 256])
@pytest.mark.parametrize("hidden_size", [1024, 5120, 14336])
def test_silu_block_quant_edge_cases(
    default_vllm_config, dtype: torch.dtype, batch_size: int, hidden_size: int
):
    """Test edge cases: single token, large batch, large hidden size."""
    torch.set_default_device("cuda")
    x = torch.randn(batch_size, hidden_size * 2, dtype=dtype, device="cuda")

    out, scales = ops.silu_and_mul_per_block_quant(
        x,
        group_size=128,
        quant_dtype=current_platform.fp8_dtype(),
        is_scale_transposed=False,
    )

    assert out.shape == (batch_size, hidden_size)
    assert out.dtype == current_platform.fp8_dtype()
    assert scales.dtype == torch.float32
    assert not torch.isnan(out.float()).any()
    assert not torch.isnan(scales).any()
    assert not torch.isinf(scales).any()


@large_gpu_test(min_gb=24)
@torch.inference_mode()
def test_silu_block_quant_int32_offset_overflow(default_vllm_config):
    """Token offsets beyond INT32_MAX must not wrap (issue #53390)."""
    hidden_size = 16384
    group_size = 128
    quant_dtype = current_platform.fp8_dtype()
    # Smallest batch whose last token's input offset (token_idx * 2 *
    # hidden_size) exceeds INT32_MAX.
    num_tokens = (2**31 - 1) // (2 * hidden_size) + 2

    x = torch.randn(num_tokens, hidden_size * 2, dtype=torch.bfloat16, device="cuda")
    out, scales = ops.silu_and_mul_per_block_quant(
        x, group_size, quant_dtype, None, False
    )
    torch.accelerator.synchronize()

    expected_out, expected_scales = ops.silu_and_mul_per_block_quant(
        x[-1:].contiguous(), group_size, quant_dtype, None, False
    )
    assert torch.equal(scales[-1:], expected_scales)
    assert torch.equal(out[-1:], expected_out)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_silu_and_mul_per_block_quant_vec_matches_scalar(
    default_vllm_config,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: int,
    is_scale_transposed: bool,
) -> None:
    """The vectorized kernel (large, 16B-aligned inputs) must match the
    one-block-per-group kernel bitwise; a 2-byte-misaligned view of the same
    values forces the latter."""
    num_tokens, hidden_size = 1024, 1536
    x = torch.randn(num_tokens, 2 * hidden_size, dtype=dtype, device="cuda") * 4
    buf = torch.empty(x.numel() + 1, dtype=dtype, device="cuda")
    x_misaligned = buf[1:].view_as(x)
    x_misaligned.copy_(x)
    kwargs = dict(
        group_size=group_size,
        quant_dtype=quant_dtype,
        is_scale_transposed=is_scale_transposed,
    )
    out, scales = ops.silu_and_mul_per_block_quant(x, **kwargs)
    ref_out, ref_scales = ops.silu_and_mul_per_block_quant(x_misaligned, **kwargs)
    assert torch.equal(out.view(torch.uint8), ref_out.view(torch.uint8))
    assert torch.equal(scales, ref_scales)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("is_scale_transposed", IS_SCALE_TRANSPOSED)
@torch.inference_mode()
def test_silu_and_mul_per_block_quant_all_paths_bitwise_match(
    default_vllm_config,
    dtype: torch.dtype,
    quant_dtype: torch.dtype,
    group_size: int,
    is_scale_transposed: bool,
) -> None:
    """Verify kVec=16 (16B-aligned large grid), kVec=8 (8B-aligned), and
    scalar fallback (2B-misaligned) produce bitwise identical results,
    including odd group counts (FastDivmodU32 & tail warps)."""
    torch.random.manual_seed(0)
    # 512 x (56 * group_size) triggers kVec=16 when out is 16B-aligned;
    # 7 x (13 * group_size) exercises odd group counts & partial tail warps.
    for num_tokens, num_groups in [(7, 13), (512, 56)]:
        hidden_size = num_groups * group_size
        x = torch.randn(num_tokens, 2 * hidden_size, dtype=dtype, device="cuda") * 2.0
        buf_x = torch.empty(x.numel() + 1, dtype=dtype, device="cuda")
        x_mis = buf_x[1:].view_as(x)
        x_mis.copy_(x)

        scale_shape = (
            (num_groups, num_tokens)
            if is_scale_transposed
            else (num_tokens, num_groups)
        )
        out_v16 = torch.empty(
            (num_tokens, hidden_size), dtype=quant_dtype, device="cuda"
        )
        buf_q8 = torch.empty(
            num_tokens * hidden_size + 8, dtype=quant_dtype, device="cuda"
        )
        off8 = 8 if (buf_q8.data_ptr() % 16 == 0) else 0
        out_v8 = buf_q8[off8 : off8 + num_tokens * hidden_size].view(
            num_tokens, hidden_size
        )
        out_sca = torch.empty_like(out_v16)
        s_v16 = torch.empty(scale_shape, dtype=torch.float32, device="cuda")
        s_v8 = torch.empty_like(s_v16)
        s_sca = torch.empty_like(s_v16)

        torch.ops._C.silu_and_mul_per_block_quant(
            out_v16, x, s_v16, group_size, None, is_scale_transposed
        )
        torch.ops._C.silu_and_mul_per_block_quant(
            out_v8, x, s_v8, group_size, None, is_scale_transposed
        )
        torch.ops._C.silu_and_mul_per_block_quant(
            out_sca, x_mis, s_sca, group_size, None, is_scale_transposed
        )

        assert torch.equal(out_v16.view(torch.uint8), out_v8.view(torch.uint8))
        assert torch.equal(s_v16, s_v8)
        assert torch.equal(out_v16.view(torch.uint8), out_sca.view(torch.uint8))
        assert torch.equal(s_v16, s_sca)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@torch.inference_mode()
def test_silu_and_mul_per_block_quant_empty_and_extreme(
    default_vllm_config, dtype: torch.dtype, group_size: int
) -> None:
    """Verify M=0 empty batch, all-zero inputs, and extreme gate values."""
    fp8_dtype = current_platform.fp8_dtype()
    x0 = torch.empty((0, 2 * group_size), dtype=dtype, device="cuda")
    q0, s0 = ops.silu_and_mul_per_block_quant(x0, group_size, fp8_dtype)
    assert q0.shape == (0, group_size) and s0.shape == (0, 1)

    for x in (
        torch.zeros((16, 4 * group_size), dtype=dtype, device="cuda"),
        -2.0 - 10.0 * torch.rand((16, 4 * group_size), dtype=dtype, device="cuda"),
        -20.0 - 80.0 * torch.rand((16, 4 * group_size), dtype=dtype, device="cuda"),
        20.0 + 80.0 * torch.rand((16, 4 * group_size), dtype=dtype, device="cuda"),
    ):
        q, s = ops.silu_and_mul_per_block_quant(x, group_size, fp8_dtype)
        assert not torch.isnan(q.float()).any()
        assert torch.isfinite(s).all()


@pytest.mark.parametrize("group_size", GROUP_SIZES)
@torch.inference_mode()
def test_silu_and_mul_per_block_quant_cudagraph_and_batch_invariance(
    default_vllm_config, group_size: int
) -> None:
    """Verify CUDA Graph replay determinism and batch-size invariance across
    decode (kVec=8) and prefill (kVec=16) launch tiers."""
    torch.random.manual_seed(0)
    hidden_size = 7168
    fp8_dtype = current_platform.fp8_dtype()
    x = torch.randn((512, 2 * hidden_size), dtype=torch.bfloat16, device="cuda")
    ref_out, ref_scales = ops.silu_and_mul_per_block_quant(x, group_size, fp8_dtype)

    for m in (1, 16, 64):
        sub_out, sub_scales = ops.silu_and_mul_per_block_quant(
            x[:m].contiguous(), group_size, fp8_dtype
        )
        assert torch.equal(sub_scales, ref_scales[:m])
        assert torch.equal(sub_out.view(torch.uint8), ref_out[:m].view(torch.uint8))

    out_g = torch.empty_like(ref_out)
    scales_g = torch.empty_like(ref_scales)
    torch.ops._C.silu_and_mul_per_block_quant(
        out_g, x, scales_g, group_size, None, False
    )
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops._C.silu_and_mul_per_block_quant(
            out_g, x, scales_g, group_size, None, False
        )
    for _ in range(10):
        out_g.zero_()
        scales_g.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(scales_g, ref_scales)
        assert torch.equal(out_g.view(torch.uint8), ref_out.view(torch.uint8))
