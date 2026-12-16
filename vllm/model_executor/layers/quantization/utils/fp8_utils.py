# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from https://github.com/sgl-project/sglang/pull/2575
import functools
import json
import os
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    amax_for_moe_activation_quant,
    get_fp8_min_max,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    all_close_1d,
    per_tensor_dequantize,
)
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    get_tma_aligned_size,
    is_deep_gemm_e8m0_used,
    transform_sf_into_required_layout,
)
from vllm.utils.platform_utils import get_device_name_as_file_name

logger = init_logger(__name__)

# Pre-fill value for scale parameters whose shards load independently. The
# shards are combined with .max(), so an unloaded shard must never win; the
# smallest representable float32 guarantees that.
FP8_SCALE_SENTINEL = torch.finfo(torch.float32).min


def is_fp8(x: torch.dtype | torch.Tensor) -> bool:
    if isinstance(x, torch.Tensor):
        x = x.dtype
    return x == torch.float8_e4m3fn or x == torch.float8_e4m3fnuz


def get_fp8_block_weight_scale(layer: torch.nn.Module) -> torch.Tensor | None:
    """Return the block-FP8 weight scale for supported quant methods."""
    # Local import avoids a circular import: quark_w8a8_fp8 imports this module.
    from vllm.model_executor.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
        QuarkW8A8Fp8PerBlock,
    )

    if isinstance(
        getattr(layer, "scheme", None),
        QuarkW8A8Fp8PerBlock,
    ):
        return getattr(layer, "weight_scale", None)
    return getattr(layer, "weight_scale_inv", None)


def input_to_float8(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """This function quantizes input values to float8 values "
    "with tensor-wise quantization."""
    dtype = current_platform.fp8_dtype() if dtype is None else dtype
    finfo = torch.finfo(dtype)
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-12)
    scale = finfo.max / amax
    x_scl_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)
    return x_scl_sat.to(dtype).contiguous(), scale.float().reciprocal()


@triton.jit
def _per_token_group_quant_fp8(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    y_row_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    use_ue8m0: tl.constexpr,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group
    quantization on a tensor.
    This function converts the tensor values into float8 values.
    """
    groups_per_row = y_num_columns // group_size

    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    # Ensure offset calculations use int64 to prevent overflow
    y_ptr_offset = (row.to(tl.int64) * y_row_stride) + (
        row_g_id.to(tl.int64) * group_size
    )
    y_ptr += y_ptr_offset

    y_q_ptr_offset = g_id.to(tl.int64) * group_size
    y_q_ptr += y_q_ptr_offset
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    # Use multiply-by-reciprocal instead of division to match PyTorch's
    # tensor/scalar division precision (GPU fast-division for constexpr
    # divisors can introduce 1-ULP error that flips FP8 quantization at
    # representable-value boundaries).
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    scale_raw = _absmax * (1.0 / fp8_max)
    y_s = tl.math.exp2(tl.ceil(tl.log2(scale_raw))) if use_ue8m0 else scale_raw
    y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


@triton.jit
def _silu_mul_quant_fp8_packed_kernel(
    input_ptr,
    output_q_ptr,
    output_scale_ptr,
    expert_ids_ptr,
    expert_ends_ptr,
    M,
    input_stride_m,
    output_q_stride_m,
    output_scale_stride_k,
    clamp_limit,
    alpha,
    beta,
    N: tl.constexpr,
    GROUPS_PER_ROW: tl.constexpr,
    PACKS_PER_ROW: tl.constexpr,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PACKS_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    HAS_EXPERT_IDS: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
    RELU2: tl.constexpr = False,
):
    GROUPS_PER_PACK: tl.constexpr = 4
    hidden_size: tl.constexpr = N if RELU2 else N // 2

    pack_tile = tl.program_id(0)
    row_start = tl.program_id(1).to(tl.int64) * BLOCK_M
    row_step = tl.num_programs(1).to(tl.int64) * BLOCK_M

    if EXPERT_ALIGNMENT:
        expert = tl.program_id(2)
        previous_end = tl.load(expert_ends_ptr + expert - 1, expert > 0, other=0)
        expert_start = tl.cdiv(previous_end, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
        row_start += expert_start.to(tl.int64)
        M = tl.load(expert_ends_ptr + expert)

    groups_per_cta: tl.constexpr = PACKS_PER_CTA * GROUPS_PER_PACK
    elems_per_cta: tl.constexpr = groups_per_cta * GROUP_SIZE
    col_start = pack_tile * elems_per_cta
    col_offsets = tl.arange(0, elems_per_cta)
    row_offsets = tl.arange(0, BLOCK_M)
    pack_offsets = tl.arange(0, PACKS_PER_CTA)

    col_mask = (col_start + col_offsets) < (GROUPS_PER_ROW * GROUP_SIZE)

    # persistent with grid_m-stride loop
    while row_start < M:
        rows = row_start + row_offsets
        row_mask = rows < M
        input_mask = row_mask
        if HAS_EXPERT_IDS:
            input_mask = input_mask & (
                tl.load(expert_ids_ptr + rows, mask=row_mask, other=-1) >= 0
            )
        input_row_start = rows[:, None] * input_stride_m
        output_row_start = rows[:, None] * output_q_stride_m
        if RELU2:
            x_flat = tl.load(
                input_ptr + input_row_start + col_start + col_offsets[None, :],
                mask=input_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            y = tl.reshape(x_flat, (BLOCK_M, groups_per_cta, GROUP_SIZE))
            y = tl.maximum(y.to(tl.float32), 0.0)
            # Round through bf16 like the unfused activation.
            y = (y * y).to(tl.bfloat16).to(tl.float32)
            # UE8M0 scale: amax / fp8_max rounded up to a power of two on the
            # float bits, so exact powers of two are kept.
            absmax = tl.maximum(tl.max(tl.abs(y), axis=2), 1e-10)
            bits = (absmax * (1.0 / fp8_max)).to(tl.int32, bitcast=True)
            scale_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            inv_scale = ((254 - scale_byte) << 23).to(tl.float32, bitcast=True)
            y_q = tl.clamp(y * inv_scale[:, :, None], fp8_min, fp8_max)
        else:
            gate_flat = tl.load(
                input_ptr + input_row_start + col_start + col_offsets[None, :],
                mask=input_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            up_flat = tl.load(
                input_ptr
                + input_row_start
                + hidden_size
                + col_start
                + col_offsets[None, :],
                mask=input_mask[:, None] & col_mask[None, :],
                other=0.0,
            )

            gate = tl.reshape(gate_flat, (BLOCK_M, groups_per_cta, GROUP_SIZE)).to(
                tl.float32
            )
            up = tl.reshape(up_flat, (BLOCK_M, groups_per_cta, GROUP_SIZE)).to(
                tl.float32
            )

            if HAS_CLAMP:
                gate = tl.minimum(gate, clamp_limit)
                up = tl.clamp(up, -clamp_limit, clamp_limit)

            # Unified gated activation: silu == swigluoai with alpha=1, beta=0.
            #   glu = gate * sigmoid(alpha * gate); y = (up + beta) * glu
            glu = gate / (1.0 + tl.exp(-gate * alpha))
            y = (up + beta) * glu
            # Round through bf16 to match unfused precision path
            y = y.to(tl.bfloat16).to(tl.float32)

            absmax = tl.max(tl.abs(y), axis=2)
            scale_raw = tl.maximum(absmax / fp8_max, 1e-10)
            exponent = tl.ceil(tl.log2(scale_raw))
            scale = tl.math.exp2(exponent)

            y_q = tl.clamp(y / scale[:, :, None], fp8_min, fp8_max)
            scale_byte = tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.int32)

        y_q_flat = tl.reshape(y_q, (BLOCK_M, elems_per_cta))
        tl.store(
            output_q_ptr + output_row_start + col_start + col_offsets[None, :],
            y_q_flat.to(output_q_ptr.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )

        scale_bytes = tl.reshape(scale_byte, (BLOCK_M, PACKS_PER_CTA, GROUPS_PER_PACK))
        shifts = tl.arange(0, GROUPS_PER_PACK) * 8
        packed_scale = tl.sum(scale_bytes << shifts[None, None, :], axis=2)

        scale_pack = pack_tile * PACKS_PER_CTA + pack_offsets
        scale_ptrs = (
            output_scale_ptr
            + scale_pack[None, :] * output_scale_stride_k
            + rows[:, None]
        )
        tl.store(
            scale_ptrs,
            packed_scale,
            mask=row_mask[:, None] & (scale_pack[None, :] < PACKS_PER_ROW),
        )

        row_start += row_step


def silu_mul_quant_fp8_packed_triton(
    input: torch.Tensor,
    group_size: int = 128,
    output_q: torch.Tensor | None = None,
    clamp_limit: float | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    *,
    expert_ends: torch.Tensor | None = None,
    expert_alignment: int = 0,
    expert_ids: torch.Tensor | None = None,
    relu2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse activation and FP8 quantization, optionally skipping expert padding.

    `expert_ends` uses DeepGEMM's prefix-sum layout: each entry is the
    exclusive end of an expert's live rows, including earlier alignment gaps.
    An expert starts at the preceding end rounded up to `expert_alignment`.
    Padding outputs are left unwritten and must not be consumed as live rows.
    `expert_ids` instead marks live rows directly for already grouped input.
    Without `expert_ends`, the original dense launch configuration is used
    and the metadata loads are compiled out.

    `relu2` applies the non-gated `relu(x)²` to all `N` columns instead of the
    gated SiLU, with the UE8M0 scale rounded up on its float bits.
    """
    assert input.dim() == 2
    assert input.is_contiguous()
    assert not (relu2 and (clamp_limit is not None or alpha != 1.0 or beta != 0.0))

    M, N = input.shape
    if expert_ids is not None:
        assert expert_ids.shape == (M,) and expert_ids.is_contiguous()
    hidden_size = N if relu2 else N // 2

    assert hidden_size % group_size == 0

    fp8_dtype = torch.float8_e4m3fn
    finfo = torch.finfo(fp8_dtype)
    fp8_min, fp8_max = finfo.min, finfo.max

    groups_per_row = hidden_size // group_size
    groups_per_pack = 4  # pack 4 UE8M0 scales to a single INT32
    packs_per_row = triton.cdiv(groups_per_row, groups_per_pack)

    if output_q is None:
        output_q = torch.empty((M, hidden_size), dtype=fp8_dtype, device=input.device)

    aligned_m = triton.cdiv(M, 4) * 4
    output_scale_packed = torch.empty(
        (packs_per_row, aligned_m),
        dtype=torch.int32,
        device=input.device,
    ).T[:M, :]

    # Tuned for group_size=32 (MXFP8) and group_size=128 (DeepSeek-V4)
    num_warps = 4
    num_stages = 2
    if group_size < 128:
        BM = 1
        packs_per_cta = 8
    else:
        BM = 1 if M < 512 else 4
        packs_per_cta = 2 if M < 512 else 1

    grid_n = triton.cdiv(packs_per_row, packs_per_cta)
    grid_m = min(triton.cdiv(M, BM), 4096)
    grid: tuple[int, ...] = (grid_n, grid_m)
    if expert_ends is not None:
        assert expert_ends.ndim == 1 and expert_ends.numel() > 0
        assert expert_ends.dtype == torch.int32
        assert expert_ends.device == input.device and expert_ends.is_contiguous()
        assert expert_alignment > 0
        num_experts = expert_ends.numel()
        # Bound empty CTAs while retaining enough parallelism for full experts.
        max_ctas = 4096 if group_size < 128 else 8192
        grid_m = min(
            triton.cdiv(M, BM * num_experts),
            max(1, triton.cdiv(max_ctas, grid_n * num_experts)),
        )
        grid = (grid_n, grid_m, num_experts)
    else:
        assert expert_alignment == 0

    has_clamp = clamp_limit is not None
    _silu_mul_quant_fp8_packed_kernel[grid](
        input,
        output_q,
        output_scale_packed,
        expert_ids,
        expert_ends,
        M,
        input.stride(0),
        output_q.stride(0),
        output_scale_packed.stride(1),
        clamp_limit if has_clamp else 0.0,
        alpha,
        beta,
        N=N,
        GROUPS_PER_ROW=groups_per_row,
        PACKS_PER_ROW=packs_per_row,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        GROUP_SIZE=group_size,
        PACKS_PER_CTA=packs_per_cta,
        BLOCK_M=BM,
        HAS_CLAMP=has_clamp,
        HAS_EXPERT_IDS=expert_ids is not None,
        EXPERT_ALIGNMENT=expert_alignment,
        RELU2=relu2,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return output_q, output_scale_packed


@triton.jit
def _silu_mul_per_token_group_quant_fp8_colmajor(
    y_ptr,  # [M, N]
    y_q_ptr,  # [M, N // 2]
    y_s_ptr,  # [M, (N // 2) // GROUP_SIZE]
    expert_ends_ptr,
    M,  # num tokens
    N,  # intermediate size
    # Stride
    y_s_col_stride: tl.int64,
    # Information for float8
    eps,
    clamp_limit,
    alpha,
    beta,
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    use_ue8m0: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    # Meta-parameters
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
):
    """Each thread block (BLOCK_N) computes [BLOCK_M, GROUP_SIZE] act-mul outputs. Then
    the thread block quantizes the [BLOCK_M, GROUP_SIZE] block of values and fills
    the outputs tensors at the right positions.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    N_2 = N // 2

    m_offset = pid_m.to(tl.int64) * BLOCK_M
    n_offset = pid_n.to(tl.int64) * BLOCK_N
    row_step = tl.num_programs(0).to(tl.int64) * BLOCK_M
    num_iterations = 1
    if EXPERT_ALIGNMENT:
        expert = tl.program_id(2)
        previous_end = tl.load(expert_ends_ptr + expert - 1, expert > 0, other=0)
        expert_start = tl.cdiv(previous_end, EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
        m_offset += expert_start.to(tl.int64)
        M = tl.load(expert_ends_ptr + expert)
        num_iterations = tl.cdiv(tl.maximum(M - m_offset, 0), row_step)

    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)

    for _ in range(num_iterations):
        base_y_ptr = y_ptr + m_offset * N + n_offset

        act_in_ptrs = base_y_ptr + offs_m[:, None] * N + offs_n[None, :]

        if EXPERT_ALIGNMENT:
            live = m_offset + offs_m < M
            act_in = tl.load(act_in_ptrs, live[:, None], other=0)
            mul_in = tl.load(act_in_ptrs + N_2, live[:, None], other=0)
        else:
            act_in = tl.load(act_in_ptrs)
            mul_in = tl.load(act_in_ptrs + N_2)

        # silu & mul — match C++ silu_and_mul: clamp in fp32 then store back to the
        # input dtype, run silu in fp32 then narrow, and do the mul at input
        # precision so HAS_CLAMP True/False share the same multiplication path.
        if HAS_CLAMP:
            act_in = tl.minimum(act_in.to(tl.float32), clamp_limit).to(
                y_ptr.dtype.element_ty
            )
            mul_in = tl.clamp(mul_in.to(tl.float32), -clamp_limit, clamp_limit).to(
                y_ptr.dtype.element_ty
            )
        # Unified gated activation: silu == swigluoai with alpha=1, beta=0.
        #   glu = gate * sigmoid(alpha * gate); y = (up + beta) * glu
        # Keep glu/up at input precision (narrow before the mul) so the alpha=1,
        # beta=0 defaults match the C++ silu_and_mul path bit-for-bit.
        act_in = act_in.to(tl.float32)
        glu = (act_in / (1.0 + tl.exp(-act_in * alpha))).to(y_ptr.dtype.element_ty)
        up = (mul_in.to(tl.float32) + beta).to(y_ptr.dtype.element_ty)
        y = (glu * up).to(tl.float32)

        # quant
        _absmax = tl.maximum(tl.max(tl.abs(y), axis=1), eps)
        scale_raw = _absmax * (1.0 / fp8_max)
        y_s = tl.math.exp2(tl.ceil(tl.log2(scale_raw))) if use_ue8m0 else scale_raw
        y_s = tl.reshape(y_s, (BLOCK_M, 1))
        y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

        # store y_q
        base_y_q_ptr = y_q_ptr + m_offset * N_2 + n_offset
        y_q_ptrs = base_y_q_ptr + offs_m[:, None] * N_2 + offs_n[None, :]
        if EXPERT_ALIGNMENT:
            tl.store(y_q_ptrs, y_q, live[:, None])
        else:
            tl.store(y_q_ptrs, y_q)

        # store y_s
        group_id = n_offset // GROUP_SIZE
        base_y_s_ptr = y_s_ptr + group_id * y_s_col_stride + m_offset
        y_s_ptrs = base_y_s_ptr + offs_m
        y_s = tl.reshape(y_s, (BLOCK_M,))
        if EXPERT_ALIGNMENT:
            tl.store(y_s_ptrs, y_s, live)
        else:
            tl.store(y_s_ptrs, y_s)

        m_offset += row_step


def silu_mul_per_token_group_quant_fp8_colmajor(
    input: torch.Tensor,  # [M, N]
    output: torch.Tensor | None = None,  # [M, N // 2]
    use_ue8m0: bool | None = None,
    eps: float = 1e-10,
    clamp_limit: float | None = None,
    group_size: int = 128,
    alpha: float = 1.0,
    beta: float = 0.0,
    *,
    expert_ends: torch.Tensor | None = None,
    expert_alignment: int = 0,
):
    """Gated activation + block-fp8 quant. `alpha`/`beta` select the gate
    (silu: alpha=1, beta=0; swigluoai: alpha, beta from config).

    Optional expert endpoints follow DeepGEMM's prefix-sum layout. Padding
    values and scales are left unwritten and must not be consumed as live rows.
    """
    GROUP_SIZE = group_size
    assert input.ndim == 2
    if output is not None:
        assert output.ndim == 2
    assert input.size(0) % GROUP_SIZE == 0
    assert input.size(1) % (GROUP_SIZE * 2) == 0

    if use_ue8m0 is None:
        use_ue8m0 = is_deep_gemm_e8m0_used()

    M, N = input.size()
    N_2 = N // 2

    fp8_dtype = current_platform.fp8_dtype()
    if output is None:
        output = torch.empty((M, N_2), dtype=fp8_dtype, device=input.device)

    output_scales = torch.empty(
        ((N_2 // GROUP_SIZE), M), dtype=torch.float32, device=input.device
    ).transpose(0, 1)

    BLOCK_M = 8
    BLOCK_N = GROUP_SIZE
    assert M % BLOCK_M == 0
    assert N_2 % BLOCK_N == 0

    # Using the default value (240.0) from pytorch will cause accuracy
    # issue on dynamic quantization models. Here use 224.0 for fnuz on ROCm
    # platforms that use the torch.float8_e4m3fnuz dtype.
    finfo = torch.finfo(fp8_dtype)
    fp8_min = -224.0 if current_platform.is_fp8_fnuz() else finfo.min
    fp8_max = 224.0 if current_platform.is_fp8_fnuz() else finfo.max

    # Force even division so we can avoid edgecases within the kernel.
    assert M % BLOCK_M == 0
    assert N_2 % BLOCK_N == 0
    grid: tuple[int, ...] = (M // BLOCK_M, N_2 // BLOCK_N)
    if expert_ends is not None:
        assert expert_ends.ndim == 1 and expert_ends.numel() > 0
        assert expert_ends.dtype == torch.int32
        assert expert_ends.device == input.device and expert_ends.is_contiguous()
        assert expert_alignment > 0 and expert_alignment % BLOCK_M == 0
        num_experts = expert_ends.numel()
        grid_m = min(
            triton.cdiv(M, BLOCK_M * num_experts),
            max(1, triton.cdiv(8192, grid[1] * num_experts)),
        )
        grid = (grid_m, grid[1], num_experts)
    else:
        assert expert_alignment == 0

    has_clamp = clamp_limit is not None
    _silu_mul_per_token_group_quant_fp8_colmajor[grid](
        input,
        output,
        output_scales,
        expert_ends,
        M,
        N,
        output_scales.stride(-1),
        eps,
        clamp_limit if has_clamp else 0.0,
        alpha,
        beta,
        fp8_min,
        fp8_max,
        use_ue8m0,
        has_clamp,
        GROUP_SIZE,
        BLOCK_M,
        BLOCK_N,
        expert_alignment,
    )

    return output, output_scales


@triton.jit
def _per_token_group_quant_fp8_colmajor(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    y_row_stride,
    # Stride from one column to the next of y_s
    y_s_col_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    fp8_min: tl.constexpr,
    fp8_max: tl.constexpr,
    use_ue8m0: tl.constexpr,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    """A Triton-accelerated function to perform per-token-group
    quantization on a tensor.
    This function converts the tensor values into float8 values.
    """
    groups_per_row = y_num_columns // group_size

    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    # Ensure offset calculations use int64 to prevent overflow
    y_ptr_offset = (row.to(tl.int64) * y_row_stride) + (
        row_g_id.to(tl.int64) * group_size
    )
    y_ptr += y_ptr_offset

    y_q_ptr_offset = g_id.to(tl.int64) * group_size
    y_q_ptr += y_q_ptr_offset

    # Convert g_id the flattened block coordinate to 2D so we can index
    # into the output y_scales matrix
    blocks_per_row = y_num_columns // group_size
    scale_col = g_id % blocks_per_row
    scale_row = g_id // blocks_per_row
    # Ensure offset calculation uses int64 for y_s_ptr
    y_s_ptr_offset = (scale_col.to(tl.int64) * y_s_col_stride) + scale_row.to(tl.int64)
    y_s_ptr += y_s_ptr_offset

    cols = tl.arange(0, BLOCK)  # group_size <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)
    scale_raw = _absmax * (1.0 / fp8_max)
    y_s = tl.math.exp2(tl.ceil(tl.log2(scale_raw))) if use_ue8m0 else scale_raw
    y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: torch.dtype | None = None,
    column_major_scales: bool = False,
    tma_aligned_scales: bool = False,
    out_q: torch.Tensor | None = None,
    use_ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Function to perform per-token-group quantization on an input tensor `x`.
    It converts the tensor values into signed float8 values and returns the
    quantized tensor along with the scaling factor used for quantization.

    Args:
        x: The input tensor with ndim >= 2.
        group_size: The group size used for quantization.
        eps: The minimum to avoid dividing zero.
        dtype: The dtype of output tensor. Note that only `torch.float8_e4m3fn`
            is supported for now.
        column_major_scales: Outputs scales in column major.
        tma_aligned_scales: Outputs scales in TMA-aligned layout.
        out_q: Optional output tensor. If not provided, function will create.
        use_ue8m0: If True, round each scale down to a power of two (UE8M0
            format). None defers to the platform default.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The quantized tensor and the
        scaling factor.

    """
    if use_ue8m0 is None:
        use_ue8m0 = is_deep_gemm_e8m0_used()
    dtype = current_platform.fp8_dtype() if dtype is None else dtype
    assert x.shape[-1] % group_size == 0, (
        f"the last dimension of `x` {x.shape[-1]} must be divisible "
        f"by `group_size` {group_size}"
    )
    assert x.stride(-1) == 1, "`x` groups must be contiguous"

    fp8_min, fp8_max = get_fp8_min_max()

    assert out_q is None or out_q.shape == x.shape
    x_q = out_q
    if x_q is None:
        x_q = torch.empty(x.shape, device=x.device, dtype=dtype)

    # Allocate the scale tensor in either row- or column-major format.
    if column_major_scales:
        if tma_aligned_scales:
            m = x.shape[-2]
            sf_k = x.shape[-1] // group_size
            tma_aligned_m = get_tma_aligned_size(m, 4)
            shape = x.shape[:-2] + (m, sf_k)
            stride = (
                (1, tma_aligned_m)
                if x.dim() == 2
                else (tma_aligned_m * sf_k, 1, tma_aligned_m)
            )
            x_s = torch.empty_strided(
                shape, stride, device=x.device, dtype=torch.float32
            )
        else:
            shape = x.shape[:-2] + (x.shape[-1] // group_size, x.shape[-2])
            x_s = torch.empty(shape, device=x.device, dtype=torch.float32).permute(
                -1, -2
            )
    else:
        shape = x.shape[:-1] + (x.shape[-1] // group_size,)
        x_s = torch.empty(shape, device=x.device, dtype=torch.float32)

    # prefer CUDA/XPU kernel if available
    # TODO(bnell): this causes some fp8 moe test to fail.
    if (
        current_platform.is_cuda_alike() or current_platform.is_xpu()
    ) and x.is_contiguous():
        torch.ops._C.per_token_group_fp8_quant(
            x,
            x_q,
            x_s,
            group_size,
            eps,
            fp8_min,
            fp8_max,
            use_ue8m0,
            column_major_scales,
            tma_aligned_scales,
        )
        return x_q, x_s

    # TRITON FALLBACK
    M = x.numel() // group_size
    N = group_size
    BLOCK = triton.next_power_of_2(N)
    # heuristics for number of warps
    num_warps = min(max(BLOCK // 256, 1), 8)
    num_stages = 1
    if column_major_scales:
        _per_token_group_quant_fp8_colmajor[(M,)](
            x,
            x_q,
            x_s,
            group_size,
            x.shape[1],
            x.stride(0),
            x_s.stride(1),
            eps,
            fp8_min=fp8_min,
            fp8_max=fp8_max,
            use_ue8m0=use_ue8m0,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _per_token_group_quant_fp8[(M,)](
            x,
            x_q,
            x_s,
            group_size,
            x.shape[1],
            x.stride(0),
            eps,
            fp8_min=fp8_min,
            fp8_max=fp8_max,
            use_ue8m0=use_ue8m0,
            BLOCK=BLOCK,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return x_q, x_s


def per_token_group_quant_fp8_packed_for_deepgemm(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    use_ue8m0: bool | None = None,
    out_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 per-token-group quantization for DeepGEMM.

    Returns:
        (x_q, x_s_packed)
            x_q: FP8 activations, same shape as `x`.
            x_s_packed: Int32 tensor with logical shape
                        [mn, ceil(num_groups_per_row / 4)], laid out with
                        TMA-aligned stride along the packed-K dimension

    """
    if use_ue8m0 is None:
        use_ue8m0 = is_deep_gemm_e8m0_used()
    # for DeepGEMM UE8M0-packed layout we *require* UE8M0 scales.
    assert use_ue8m0, (
        "per_token_group_quant_fp8_packed_for_deepgemm requires UE8M0 scales."
    )

    dtype = current_platform.fp8_dtype()
    assert x.shape[-1] % group_size == 0, (
        f"the last dimension of `x` {x.shape[-1]} must be divisible "
        f"by `group_size` {group_size}"
    )
    assert x.stride(-1) == 1, "`x` groups must be contiguous"

    fp8_min, fp8_max = get_fp8_min_max()

    # compute DeepGEMM-style packed scale tensor shape.
    hidden_dim = x.shape[-1]
    mn = x.numel() // hidden_dim
    num_groups_per_row = hidden_dim // group_size
    k_num_packed_sf_k = (num_groups_per_row + 3) // 4
    tma_aligned_mn = ((mn + 3) // 4) * 4

    x_s_packed = torch.empty_strided(
        (mn, k_num_packed_sf_k),
        (1, tma_aligned_mn),
        device=x.device,
        dtype=torch.int32,
    )

    # Native kernel (libtorch stable); used with DeepGEMM on CUDA and
    # available on ROCm for the same packed UE8M0 scale layout.
    assert current_platform.is_cuda_alike(), (
        "per_token_group_quant_fp8_packed_for_deepgemm requires a CUDA or ROCm GPU."
    )

    x_contiguous = x.contiguous()
    if out_q is not None:
        x_q_local = out_q
    else:
        x_q_local = torch.empty_like(x_contiguous, device=x.device, dtype=dtype)

    torch.ops._C.per_token_group_fp8_quant_packed(
        x_contiguous,
        x_q_local,
        x_s_packed,
        group_size,
        eps,
        fp8_min,
        fp8_max,
    )

    # return a tensor with the original logical shape.
    x_q = x_q_local.view_as(x)
    return x_q, x_s_packed


@triton.jit
def _w8a8_triton_block_scaled_mm(
    # Pointers to inputs and output
    A,
    B,
    C,
    As,
    Bs,
    # Shape for matmul
    M,
    N,
    K,
    # Block size for block-wise quantization
    group_n,
    group_k,
    # Stride for inputs and output
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    EVEN_K: tl.constexpr = False,
    SWAP_AB: tl.constexpr = False,
    SPLIT_K: tl.constexpr = 1,
):
    """Triton-accelerated function used to perform linear operations (dot
    product) on input tensors `A` and `B` with block-wise quantization, and
    store the result in output tensor `C`.
    """
    pid = tl.program_id(axis=0)
    num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    if SPLIT_K > 1:
        split = tl.program_id(axis=1)
        tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
        first_tile = split * tiles_per_split
        last_tile = tl.minimum(first_tile + tiles_per_split, num_k_tiles)
        C = C + split.to(tl.int64) * M * N
    else:
        first_tile = 0
        last_tile = num_k_tiles

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # The element offsets into A, B and C reach M * K, N * K and M * N, which can
    # pass 2**31. The launcher sets A_LARGE, B_LARGE and C_LARGE for those tensors,
    # and their row indices become int64; a call with all three unset compiles to
    # the int32 kernel unchanged.
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    if A_LARGE:
        offs_am = offs_am.to(tl.int64)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    if B_LARGE:
        offs_bn = offs_bn.to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = (
        A
        + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        + first_tile * BLOCK_SIZE_K * stride_ak
    )
    b_ptrs = (
        B
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        + first_tile * BLOCK_SIZE_K * stride_bk
    )

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    if SWAP_AB:
        accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(first_tile, last_tile):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_mask = offs_k < K - k * BLOCK_SIZE_K
            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)

        k_start = k * BLOCK_SIZE_K
        offs_ks = k_start // group_k
        a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
        b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)

        if SWAP_AB:
            accumulator += (
                tl.dot(tl.trans(b), tl.trans(a)) * b_s[:, None] * a_s[None, :]
            )
        else:
            accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if SWAP_AB:
        accumulator = tl.trans(accumulator)

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    pid_cm = pid_m
    if C_LARGE:
        pid_cm = pid_m.to(tl.int64)
    offs_cm = pid_cm * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def _reduce_block_fp8_split_k(
    Parts,
    Out,
    elements,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS).to(tl.int64)
    mask = offsets[None, :] < elements
    vals = tl.load(
        Parts + splits[:, None] * elements + offsets[None, :],
        mask=mask,
        other=0.0,
    )
    out = tl.sum(vals, axis=0)
    if Out.dtype.element_ty == tl.bfloat16:
        out = out.to(tl.bfloat16)
    elif Out.dtype.element_ty == tl.float16:
        out = out.to(tl.float16)
    tl.store(Out + offsets, out, mask=offsets < elements)


@functools.lru_cache(maxsize=None)
def _get_cuda_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache
def get_w8a8_block_fp8_configs(
    N: int, K: int, block_n: int, block_k: int
) -> dict[int, Any] | None:
    """Return optimized configurations for the w8a8 block fp8 kernel.
    The return value will be a dictionary that maps an irregular grid of
    batch sizes to configurations of the w8a8 block fp8 kernel. To evaluate the
    kernel on a given batch size bs, the closest batch size in the grid should
    be picked and the associated configuration chosen to invoke the kernel.
    """
    # First look up if an optimized configuration is available in the configs
    # directory
    device_name = get_device_name_as_file_name()
    json_file_name = f"N={N},K={K},device_name={device_name},dtype=fp8_w8a8,block_shape=[{block_n},{block_k}].json"  # noqa: E501

    config_file_path = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "configs", json_file_name
    )
    if os.path.exists(config_file_path):
        with open(config_file_path) as f:
            logger.info(
                "Using configuration from %s for W8A8 Block FP8 kernel.",
                config_file_path,
            )
            # If a configuration has been found, return it
            return {int(key): val for key, val in json.load(f).items()}

    # If no optimized configuration is available, we will use the default
    # configuration
    logger.warning(
        "Using default W8A8 Block FP8 kernel config. Performance might "
        "be sub-optimal! Config file not found at %s",
        config_file_path,
    )
    return None


def w8a8_triton_block_scaled_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """This function performs matrix multiplication with block-wise
    quantization.
    It takes two input tensors `A` and `B` with scales `As` and `Bs`.
    The output is returned in the specified `output_dtype`.

    Args:
        A: The input tensor, e.g., activation.
        B: The input tensor, e.g., weight.
        As: The per-token-group quantization scale for `A`.
        Bs: The per-block quantization scale for `B`.
        block_size: The block size for per-block quantization. It should
            be 2-dim, e.g., [128, 128].
        output_dtype: The dtype of the returned tensor.

    Returns:
        torch.Tensor: The result of matmul.

    """
    _on_gfx1250 = False
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1250

        _on_gfx1250 = on_gfx1250()

    if _on_gfx1250:
        # Torch upcast reference: dequantize A,B to fp32 and matmul in fp32.
        # Avoids the gfx1250 native-fp8 block GEMM NaN bug. Correct but slow.
        _bn, _bk = block_size[0], block_size[1]
        _As = (
            _upcast_e8m0_to_fp32(As)
            if As.dtype == torch.float8_e8m0fnu
            else As.to(torch.float32)
        )
        _Bs = (
            _upcast_e8m0_to_fp32(Bs)
            if Bs.dtype == torch.float8_e8m0fnu
            else Bs.to(torch.float32)
        )
        _K = A.shape[-1]
        _N = B.shape[0]
        _Af = A.to(torch.float32).reshape(-1, _K)
        _Asf = (
            _As.to(torch.float32)
            .reshape(-1, _As.shape[-1])
            .repeat_interleave(_bk, dim=1)[:, :_K]
        )
        _Bf = B.to(torch.float32)
        _Bsf = _Bs.repeat_interleave(_bn, dim=0).repeat_interleave(_bk, dim=1)[:_N, :_K]
        _out = (_Af * _Asf) @ (_Bf * _Bsf).t()
        return _out.to(output_dtype).reshape(*A.shape[:-1], _N)

    assert len(block_size) == 2
    block_n, block_k = block_size[0], block_size[1]

    # Triton cannot currently bind E8M0 scale tensors directly. Checkpoints
    # with exponent-only UE8M0 scales (e.g. DeepSeek-V4) are decoded to fp32
    # before launching the kernel.
    if As.dtype == torch.float8_e8m0fnu:
        As = _upcast_e8m0_to_fp32(As).contiguous()
    if Bs.dtype == torch.float8_e8m0fnu:
        Bs = _upcast_e8m0_to_fp32(Bs).contiguous()

    assert A.shape[-1] == B.shape[-1]
    assert A.shape[:-1] == As.shape[:-1] and A.is_contiguous()
    assert triton.cdiv(A.shape[-1], block_k) == As.shape[-1]
    M = A.numel() // A.shape[-1]

    assert B.ndim == 2 and Bs.ndim == 2
    N, K = B.shape
    assert triton.cdiv(N, block_n) == Bs.shape[0]
    assert triton.cdiv(K, block_k) == Bs.shape[1]

    C_shape = A.shape[:-1] + (N,)
    C = A.new_empty(C_shape, dtype=output_dtype)

    if envs.VLLM_BATCH_INVARIANT:
        configs = None  # use the default config
    else:
        configs = get_w8a8_block_fp8_configs(N, K, block_size[0], block_size[1])
    if configs:
        # Get the optimal config if there is one
        config = dict(configs[min(configs.keys(), key=lambda x: abs(x - M))])
    elif (
        not envs.VLLM_BATCH_INVARIANT
        and current_platform.is_cuda()
        and block_n == 128
        and block_k == 128
        and M <= 64
    ):
        # SM-aware decode heuristic for unconfigured CUDA GPUs (e.g. SM89
        # RTX 4090 / L20 / L40S): narrow tiles + Split-K saturate wide SMs,
        # and SWAP_AB transposes small-M MMAs for better tensor-core tiling.
        bm = 16 if M <= 16 else (32 if M <= 32 else 64)
        bn = 64 if N <= 8192 else 128
        dev_idx = (
            A.device.index
            if A.device.index is not None
            else torch.cuda.current_device()
        )
        sm_count = _get_cuda_sm_count(dev_idx)
        base_blocks = triton.cdiv(M, bm) * triton.cdiv(N, bn)
        k_tiles = K // block_k
        split_k = 1
        if K % block_k == 0 and base_blocks < sm_count and k_tiles >= 4:
            for cand in (8, 4, 2):
                if k_tiles >= cand * 2 and base_blocks * (cand // 2) < sm_count * 2:
                    split_k = cand
                    break
        config = {
            "BLOCK_SIZE_M": bm,
            "BLOCK_SIZE_N": bn,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 8,
            "SWAP_AB": M <= 16,
            "SPLIT_K": split_k,
            "num_warps": 4,
            "num_stages": 3,
        }
    else:
        # Default config
        # Block-wise quant: BLOCK_SIZE_N must be divisible by block_size[0]
        # BLOCK_SIZE_K must be divisible by block_size[1]
        config = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": block_size[0],
            "BLOCK_SIZE_K": block_size[1],
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 2,
        }

    if envs.VLLM_BATCH_INVARIANT:
        config.pop("SPLIT_K", None)
        config.pop("SWAP_AB", None)

    split_k = int(config.get("SPLIT_K", 1))
    if split_k > 1:
        if split_k & (split_k - 1) != 0:
            raise ValueError(f"SPLIT_K must be power of 2, got {split_k}")
        partials = A.new_empty((split_k, M, N), dtype=torch.float32)
        out_buf = partials
        out_stride_m, out_stride_n = partials.stride(-2), partials.stride(-1)
    else:
        out_buf = C
        out_stride_m, out_stride_n = C.stride(-2), C.stride(-1)

    even_k = (K % config["BLOCK_SIZE_K"]) == 0

    def grid(META):
        blocks = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(
            N, META["BLOCK_SIZE_N"]
        )
        return (blocks, split_k) if split_k > 1 else (blocks,)

    _w8a8_triton_block_scaled_mm[grid](
        A,
        B,
        out_buf,
        As,
        Bs,
        M,
        N,
        K,
        block_n,
        block_k,
        A.stride(-2),
        A.stride(-1),
        B.stride(1),
        B.stride(0),
        out_stride_m,
        out_stride_n,
        As.stride(-2),
        As.stride(-1),
        Bs.stride(1),
        Bs.stride(0),
        A_LARGE=A.numel() > 2**31,
        B_LARGE=B.numel() > 2**31,
        C_LARGE=out_buf.numel() > 2**31,
        EVEN_K=even_k,
        **config,
    )

    if split_k > 1:
        elements = M * N
        _reduce_block_fp8_split_k[(triton.cdiv(elements, 256),)](
            partials,
            C.view(-1),
            elements,
            SPLITS=split_k,
            BLOCK=256,
        )

    return C


def requant_weight_ue8m0_inplace(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: Sequence[int] = (128, 128),
) -> None:
    """Re-quantise *weight* so that its per-block scaling factors are in the
    UE8M0 (power-of-two) format expected by the new DeepGEMM kernels inplace.

    Args:
        weight: Block-quantised weight tensor stored in `torch.float8_e4m3fn`.
            Expected shape `(..., M, K)`.
        weight_scale: Corresponding per-block scale tensor (`torch.float32`)
            with shape `(..., M // block_size[0], K // block_size[1])`.
        block_size: 2-element iterable `[block_m, block_k]` describing the
            block quantisation granularity.

    """
    if weight.numel() == 0:
        return

    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"Expected *weight* to be torch.float8_e4m3fn, got {weight.dtype} instead."
        )

    from vllm.utils.deep_gemm import per_block_cast_to_fp8

    block_m, block_k = int(block_size[0]), int(block_size[1])

    # Flatten leading dimensions so we can iterate over the last two dims.
    leading_shape = weight.shape[:-2]
    if len(leading_shape) == 0:
        w_view = weight.unsqueeze(0)
        s_view = weight_scale.unsqueeze(0)
    else:
        w_view = weight.reshape(-1, weight.shape[-2], weight.shape[-1])
        s_view = weight_scale.reshape(-1, *weight_scale.shape[-2:])

    num_mats = w_view.size(0)
    for idx in range(num_mats):
        w_q = w_view[idx]
        s_old = s_view[idx]

        # De-quantise with the *old* scaling factors (float32).
        w_dq = dequant_block_fp8(w_q, s_old, [block_m, block_k], torch.float32)
        # Re-quantise using power-of-two scaling (UE8M0).
        w_requant, s_requant = per_block_cast_to_fp8(
            w_dq, [block_m, block_k], use_ue8m0=True
        )

        # Write back the results in-place.
        w_q.copy_(w_requant)
        s_old.copy_(s_requant)


def _upcast_e8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Upcast E8M0 (exponent-only) scale to float32.

    E8M0 stores only the 8-bit biased exponent (bias=127). To convert
    to float32 we place those 8 bits into the exponent field of an
    IEEE-754 float32 (bits 23-30) with sign=0 and mantissa=0.
    """
    exp_bits = scale.view(torch.uint8).to(torch.int32)
    fp32_bits = exp_bits << 23
    return fp32_bits.view(torch.float32)


def deepgemm_post_process_weight_scale_block(
    ws: torch.Tensor,
    mn: int,
    k: int,
    quant_block_shape: tuple[int, ...],
    num_groups: int,
    is_sfa: bool = False,
) -> torch.Tensor:
    if ws.dtype in (torch.float8_e8m0fnu, torch.uint8):
        ws = _upcast_e8m0_to_fp32(ws)
    else:
        assert ws.dtype == torch.float32, (
            f"Expected tensor scales dtype to be torch.float32 or "
            f"torch.float8_e8m0fnu or torch.uint8, got {ws.dtype} instead"
        )

    return transform_sf_into_required_layout(
        sf=ws,
        mn=mn,
        k=k,
        recipe=(1, quant_block_shape[0], quant_block_shape[1]),
        num_groups=num_groups,
        is_sfa=is_sfa,
    )


def deepgemm_post_process_fp8_weight_block(
    wq: torch.Tensor,
    ws: torch.Tensor,
    quant_block_shape: tuple[int, ...],
    use_e8m0: bool,
    is_bmm: bool = False,
    bmm_batch_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert wq.dtype == torch.float8_e4m3fn, (
        "Expected quantized tensor dtype "
        f"to be torch.float8_e4m3fn, got {wq.dtype} instead."
    )

    if ws.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        assert ws.dtype == torch.float32, (
            f"Expected tensor scales dtype to be torch.float32 or "
            f"torch.float8_e8m0fnu or torch.uint8, got {ws.dtype} instead"
        )
        if use_e8m0:
            requant_weight_ue8m0_inplace(wq, ws, block_size=quant_block_shape)

    if is_bmm:
        # Reshape 2D weight/scale to 3D for grouped BMM (einsum):
        # wq: (g*r, d) -> (g, r, d)
        # Scale dimensions follow quant_block_shape.
        g = bmm_batch_size
        assert wq.ndim == 2 and ws.ndim == 2
        d = wq.size(1)
        r = wq.size(0) // g
        wq = wq.view(g, r, d)
        ws = ws.view(g, r // quant_block_shape[0], d // quant_block_shape[1])
        dg_ws = deepgemm_post_process_weight_scale_block(
            ws=ws,
            mn=r,
            k=d,
            quant_block_shape=quant_block_shape,
            num_groups=g,
        )
        return wq, dg_ws

    original_ndim = wq.ndim
    if wq.ndim == 2:
        assert ws.ndim == 2
        wq = wq.unsqueeze(0)
        ws = ws.unsqueeze(0)

    dg_ws = deepgemm_post_process_weight_scale_block(
        ws=ws,
        mn=wq.size(1),
        k=wq.size(2),
        quant_block_shape=quant_block_shape,
        num_groups=wq.size(0),
    )

    if original_ndim == 2:
        wq = wq.squeeze(0)
        dg_ws = dg_ws.squeeze(0)

    return wq, dg_ws


def prepare_fp8_moe_layer_for_deepgemm(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    block_shape: tuple[int],
):
    w13, w13_scale = deepgemm_post_process_fp8_weight_block(
        wq=w13,
        ws=w13_scale,
        quant_block_shape=block_shape,
        use_e8m0=is_deep_gemm_e8m0_used(),
    )
    w2, w2_scale = deepgemm_post_process_fp8_weight_block(
        wq=w2,
        ws=w2_scale,
        quant_block_shape=block_shape,
        use_e8m0=is_deep_gemm_e8m0_used(),
    )

    return w13, w2, w13_scale, w2_scale


def _maybe_pad_fp8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pad the weight tensor. This is an optimization on ROCm platform, which
    can benefit from tensors located far enough from one another in memory"""
    if (
        envs.VLLM_ROCM_FP8_PADDING
        and current_platform.is_rocm()
        and weight.stride(-1) == 1
        and (weight.stride(-2) * weight.element_size()) % 512 == 0
    ):
        num_pad = 256 // weight.element_size()
        import torch.nn.functional as F

        weight = F.pad(weight, (0, num_pad), "constant", 0)[..., :-num_pad]
        torch.accelerator.empty_cache()
    return weight


def validate_fp8_block_shape(
    layer: torch.nn.Module,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    block_size: list[int],
) -> None:
    """Validate block quantization shapes for tensor parallelism."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    if getattr(layer, "allow_fp8_block_shape_mismatch", False):
        logger.debug(
            "Skipping FP8 block shape validation for layer %s due to detected"
            " mismatch allowance.",
            getattr(layer, "prefix", "<unknown>"),
        )
        return

    tp_size = getattr(layer, "tp_size", get_tensor_model_parallel_world_size())
    block_n, block_k = block_size[0], block_size[1]

    # Required by row parallel
    if (
        tp_size > 1
        and input_size // input_size_per_partition == tp_size
        and input_size_per_partition % block_k != 0
    ):
        raise ValueError(
            f"Weight input_size_per_partition = {input_size_per_partition} "
            f"is not divisible by weight quantization block_k = {block_k}."
        )

    # Required by column parallel or enabling merged weights
    is_tp_split = tp_size > 1 and output_size // sum(output_partition_sizes) == tp_size
    is_merged_gemm = len(output_partition_sizes) > 1
    if is_tp_split or is_merged_gemm:
        sizes_to_check = output_partition_sizes
        if not is_tp_split and is_merged_gemm:
            # In case of merged matrices, we allow the last
            # matrix to not be a multiple of block size
            sizes_to_check = output_partition_sizes[:-1]
        for output_partition_size in sizes_to_check:
            if output_partition_size % block_n != 0:
                raise ValueError(
                    f"Weight output_partition_size = "
                    f"{output_partition_size} is not divisible by "
                    f"weight quantization block_n = {block_n}."
                )


def validate_fp8_block_shape_moe(
    intermediate_size_per_partition: int,
    block_size: list[int],
) -> None:
    """Validate fused MoE block quantization shapes for tensor parallelism."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    tp_size = get_tensor_model_parallel_world_size()
    block_n, block_k = block_size[0], block_size[1]

    # NOTE: To ensure proper alignment of the block-wise quantization
    # scales, the output_size of the weights for both the gate and up
    # layers must be divisible by block_n.
    # Required by column parallel or enabling merged weights
    if intermediate_size_per_partition % block_n != 0:
        raise ValueError(
            f"The output_size of gate's and up's weight = "
            f"{intermediate_size_per_partition} is not divisible by "
            f"weight quantization block_n = {block_n}."
        )
    if tp_size > 1 and intermediate_size_per_partition % block_k != 0:
        # Required by row parallel
        raise ValueError(
            f"The input_size of down's weight = "
            f"{intermediate_size_per_partition} is not divisible by "
            f"weight quantization block_k = {block_k}."
        )


def create_fp8_weight_parameter(
    output_size_per_partition: int,
    input_size_per_partition: int,
    weight_loader: Callable | None,
) -> torch.nn.Parameter:
    """Create FP8 weight parameter."""
    from vllm.model_executor.parameter import ModelWeightParameter

    return ModelWeightParameter(
        data=torch.empty(
            output_size_per_partition,
            input_size_per_partition,
            dtype=torch.float8_e4m3fn,
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )


def create_fp8_scale_parameter(
    parameter_type: torch.nn.Parameter,
    output_partition_sizes: list[int],
    input_size_per_partition: int,
    block_size: list[int] | None,
    weight_loader: Callable | None,
    scale_dtype: torch.dtype | None = None,
) -> torch.nn.Parameter:
    """Create scale parameter based on quantization strategy."""
    dtype = scale_dtype if scale_dtype is not None else torch.float32
    if parameter_type == ChannelQuantScaleParameter:
        scale = parameter_type(
            data=torch.empty((sum(output_partition_sizes), 1), dtype=dtype),
            output_dim=0,
            weight_loader=weight_loader,
        )
    elif parameter_type == BlockQuantScaleParameter:
        assert block_size is not None
        block_n, block_k = block_size[0], block_size[1]
        output_size_per_partition = sum(output_partition_sizes)
        scale = parameter_type(
            data=torch.empty(
                (output_size_per_partition + block_n - 1) // block_n,
                (input_size_per_partition + block_k - 1) // block_k,
                dtype=dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
    elif parameter_type == PerTensorScaleParameter:
        scale = parameter_type(
            data=torch.empty(len(output_partition_sizes), dtype=dtype),
            weight_loader=weight_loader,
        )
    else:
        raise ValueError(f"Unknown parameter type: {parameter_type}")

    if dtype == torch.float32:
        scale[:] = torch.finfo(torch.float32).min
    set_weight_attrs(scale, {"scale_type": "weight_scale"})
    return scale


def create_fp8_input_scale(
    output_partition_sizes: list[int], weight_loader: Callable | None
) -> torch.nn.Parameter:
    """Create input scale parameter for static activation quantization."""
    from vllm.model_executor.parameter import PerTensorScaleParameter

    scale = PerTensorScaleParameter(
        data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
        weight_loader=weight_loader,
    )
    scale[:] = torch.finfo(torch.float32).min
    return scale


def process_fp8_weight_tensor_strategy(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    logical_widths: list[int],
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Requantize fused shards to one scale and return `(K, N)` weight."""
    from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
        normalize_e4m3fn_to_e4m3fnuz,
        requantize_with_max_scale,
    )

    if current_platform.is_fp8_fnuz() and weight.dtype == torch.float8_e4m3fn:
        weight, weight_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
            weight=weight, weight_scale=weight_scale, input_scale=input_scale
        )

    # Requantize with max scale
    weight_scale, weight = requantize_with_max_scale(
        weight=weight,
        weight_scale=weight_scale,
        logical_widths=logical_widths,
    )

    weight = _maybe_pad_fp8_weight(weight).t()
    return weight, weight_scale, input_scale


def process_fp8_weight_channel_strategy(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Normalize FNUZ if needed and return `(K, N)` weight."""
    from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
        normalize_e4m3fn_to_e4m3fnuz,
    )

    if current_platform.is_fp8_fnuz() and weight.dtype == torch.float8_e4m3fn:
        weight, weight_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
            weight=weight, weight_scale=weight_scale, input_scale=input_scale
        )

    return weight.t(), weight_scale, input_scale


def process_fp8_weight_block_strategy(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize FNUZ if needed and return `(N, K)` weight (no transpose)."""
    from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
        normalize_e4m3fn_to_e4m3fnuz,
    )

    if current_platform.is_fp8_fnuz() and weight.dtype == torch.float8_e4m3fn:
        if weight_scale.dtype == torch.float8_e8m0fnu:
            # UE8M0 scales: e8m0 stores exponent-only values (2^(exp-127)),
            # so doubling the dequant scale == incrementing the exponent byte
            # by 1. Convert the OCP E4M3 weight bytes to FNUZ in place by
            # reinterpreting and patching the NaN sentinel (-128 in int8),
            # then double the UE8M0 exponent so the dequantized magnitudes
            # match.
            weight_as_int8 = weight.view(torch.int8)
            ROCM_FP8_NAN_AS_INT = -128
            weight_as_int8[weight_as_int8 == ROCM_FP8_NAN_AS_INT] = 0
            weight = weight_as_int8.view(torch.float8_e4m3fnuz)
            exp_bytes = weight_scale.view(torch.uint8)
            weight_scale = (
                (exp_bytes.to(torch.int16) + 1)
                .clamp(max=254)
                .to(torch.uint8)
                .view(torch.float8_e8m0fnu)
            )
        else:
            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                weight=weight, weight_scale=weight_scale
            )

    weight = _maybe_pad_fp8_weight(weight)
    return weight, weight_scale


def process_fp8_weight_tensor_strategy_moe(
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    shard_size: int,
    num_experts: int,
    is_act_and_mul: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process moe weights for tensor-wise quantization strategy."""
    max_scales = weight_scales.max(dim=1).values

    # For w1 case (i.e. not w13): there is already just one scale per expert.
    if not is_act_and_mul:
        assert weight_scales.shape[1] == 1
        # One scale per expert
        assert max_scales.shape == (num_experts,)
        return weight, max_scales

    # For w13 case (common): require single scale for w13 per expert, but
    # on disk there is a scale for w1 and w3. Use the max to requantize.
    for expert_id in range(num_experts):
        start = 0
        for shard_id in range(2):
            dq_weight = per_tensor_dequantize(
                weight[expert_id][start : start + shard_size, :],
                weight_scales[expert_id][shard_id],
            )
            weight[expert_id][start : start + shard_size, :], _ = ops.scaled_fp8_quant(
                dq_weight, max_scales[expert_id]
            )
            start += shard_size
    return weight, max_scales


def process_fp8_input_tensor_strategy_moe(
    w13_input_scale: torch.Tensor,
    w2_input_scale: torch.Tensor,
    enable_eplb: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process moe input scales for tensor-wise quantization strategy."""
    if not all_close_1d(w13_input_scale) or not all_close_1d(w2_input_scale):
        logger.info_once(
            "Found input_scales that are not equal for "
            "fp8 MoE layer. Using the maximum across experts "
            "for each layer."
        )

    return (
        amax_for_moe_activation_quant(w13_input_scale, enable_eplb),
        amax_for_moe_activation_quant(w2_input_scale, enable_eplb),
    )


def dequant_block_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: Sequence[int],
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """`[..., N, K]` fp8 x `[..., ceil(N/bn), ceil(K/bk)]` block scales -> `out_dtype`.

    Leading dimensions (e.g. the expert dimension) are batched. The product is
    computed in fp32, `out_dtype` only controls the final cast.
    """
    n, k = weight.shape[-2:]
    bn, bk = block_size
    scale = scale_inv.to(torch.float32)
    scale = scale.repeat_interleave(bn, dim=-2)[..., :n, :]
    scale = scale.repeat_interleave(bk, dim=-1)[..., :k]
    return (weight.to(torch.float32) * scale).to(out_dtype)


# Bounds the fp32 staging memory of `dequantize_fp8_moe_weights`.
_DEQUANT_CHUNK_BYTES = 1 << 30


def dequantize_fp8_moe_weights(
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    weight_key: QuantKey,
    num_w13_shards: int,
    weight_block_size: Sequence[int] | None,
    static_input_scales: bool,
    out_dtype: torch.dtype,
) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
    """Dequantize FP8 MoE weights for online requantization.

    Args:
        w13_weight: `[E, num_w13_shards * I, K]` fp8 weights.
        w13_scale: Per `weight_key`, `[E, num_w13_shards * ceil(I / bn), ceil(K / bk)]`
            (block), `[E, num_w13_shards]` (tensor, per expert and shard) or
            `[E, num_w13_shards * I]` / `[E, num_w13_shards * I, 1]` (channel).
        w2_weight: `[E, K, I]` fp8 weights.
        w2_scale: Per `weight_key`, `[E, ceil(K / bn), ceil(I / bk)]` (block), `[E]`
            (tensor) or `[E, K]` / `[E, K, 1]` (channel).
        weight_key: The weight quantization key, per-tensor, per-channel or block.
        num_w13_shards: 2 for gated (w1, w3), else 1. Shards of a fused w13 with a
            single tensor scale are handled through the scale shape.
        weight_block_size: The `[bn, bk]` block shape, required for block scales.
        static_input_scales: Whether the checkpoint has static activation scales,
            which are not supported: w1 and w3 share one input-scale slot, which
            the layerwise loader counts twice.
        out_dtype: The dequantized dtype.

    Returns:
        An iterator of `(experts, w13, w2)` over groups of experts, bounding the
        staging memory.

    """
    if static_input_scales:
        raise NotImplementedError(
            "MoE requantization from FP8 checkpoints with static activation scales "
            "is not supported. Please open an issue."
        )
    group_shape = weight_key.scale.group_shape
    if group_shape.is_per_tensor():
        strategy = "tensor"
    elif group_shape.is_per_channel():
        strategy = "channel"
    else:
        strategy = "block"
        if weight_block_size is None:
            raise ValueError("Block-scaled FP8 weights need a weight block size.")
    num_experts = w13_weight.shape[0]
    # fp32 staging of the scaled weights and of the expanded scales, plus the
    # `out_dtype` result.
    expert_bytes = (w13_weight[0].numel() + w2_weight[0].numel()) * (
        4 + 4 + out_dtype.itemsize
    )
    experts_per_chunk = max(1, _DEQUANT_CHUNK_BYTES // expert_bytes)

    def dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """`w` is `[B, N, K]`, `scale` is `[B, ...]` broadcastable to it, or the
        block grid of it."""
        if strategy != "block":
            return (w.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)
        assert weight_block_size is not None
        n, k = w.shape[-2:]
        if (-(-n // weight_block_size[0]), -(-k // weight_block_size[1])) != tuple(
            scale.shape[-2:]
        ):
            raise ValueError(
                f"FP8 scale grid {tuple(scale.shape[-2:])} does not match block "
                f"shape {list(weight_block_size)} for a {(n, k)} weight."
            )
        return dequant_block_fp8(w, scale, weight_block_size, out_dtype)

    for start in range(0, num_experts, experts_per_chunk):
        experts = slice(start, min(start + experts_per_chunk, num_experts))
        n_exp = experts.stop - experts.start
        w13, w13_s = w13_weight[experts], w13_scale[experts]
        w2, w2_s = w2_weight[experts], w2_scale[experts]
        # Each w13 shard (w1, w3) has its own scales: dequantize them as separate
        # batch entries.
        shards = w13_s.shape[1] if strategy == "tensor" else num_w13_shards
        w13_b = w13.reshape(n_exp * shards, w13.shape[1] // shards, -1)
        if strategy == "block":
            w13_s = w13_s.reshape(n_exp * shards, w13_s.shape[1] // shards, -1)
        elif strategy == "tensor":
            w13_s = w13_s.reshape(n_exp * shards, 1, 1)
            w2_s = w2_s.reshape(n_exp, 1, 1)
        else:
            w13_s = w13_s.reshape(n_exp * shards, w13_b.shape[1], 1)
            w2_s = w2_s.reshape(n_exp, w2.shape[1], 1)
        yield experts, dequant(w13_b, w13_s).reshape(w13.shape), dequant(w2, w2_s)
