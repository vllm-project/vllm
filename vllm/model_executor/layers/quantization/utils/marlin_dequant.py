# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-throughput Triton dequantization for Marlin-repacked weights.

For compute-bound prefill / large-M batches on high-bandwidth HBM GPUs
(SM80 A100 and SM90+ H100/H200/B200), dequantizing Marlin-packed weights in
bounded N-chunks into a shared WorkspaceManager scratch buffer and executing
cuBLAS GEMM substantially outperforms weight-only Marlin MMA kernels while
capping scratch VRAM at <= 64 MiB and leaving decode (small-M) untouched.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

# Supported Marlin weight quant type IDs for hybrid prefill dequant + cuBLAS.
_QTYPE_FP8 = scalar_types.float8_e4m3fn.id
_QTYPE_U4B8 = scalar_types.uint4b8.id
_QTYPE_U4 = scalar_types.uint4.id
_QTYPE_U8B128 = scalar_types.uint8b128.id

_SUPPORTED_DEQUANT_QTYPES = frozenset(
    {_QTYPE_FP8, _QTYPE_U4B8, _QTYPE_U4, _QTYPE_U8B128}
)

# Cap temporary BF16/FP16 dequant scratch so WorkspaceManager never grows to a
# full 70B/405B weight matrix (which can reach 400-900 MiB and steal KV cache).
_MAX_DEQUANT_SCRATCH_BYTES = 64 * 1024 * 1024


def should_use_marlin_dequant_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    b_zeros: torch.Tensor | None,
    b_q_type_id: int,
    size_m: int,
    size_n: int,
    size_k: int,
    is_zp_float: bool,
) -> bool:
    """Decide whether hybrid dequant-then-cuBLAS beats weight-only marlin_gemm."""
    device = a.device
    dtype = a.dtype
    if (
        envs.VLLM_BATCH_INVARIANT
        or device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or a.ndim != 2
        or a.shape != (size_m, size_k)
        or a.stride(1) != 1
        or b_q_type_id not in _SUPPORTED_DEQUANT_QTYPES
        or global_scale is not None
        or is_zp_float
        or size_k <= 0
        or size_n <= 0
        or (size_k & 63) != 0
        or (size_n & 63) != 0
        or b_q_weight.dtype != torch.int32
        or b_q_weight.device != device
        or not b_q_weight.is_contiguous()
        or b_scales.dtype != dtype
        or b_scales.device != device
        or b_scales.ndim != 2
        or b_scales.shape[1] != size_n
        or not b_scales.is_contiguous()
    ):
        return False

    if b_bias is not None and (
        b_bias.ndim != 1
        or b_bias.shape[0] != size_n
        or b_bias.dtype != dtype
        or b_bias.device != device
        or not b_bias.is_contiguous()
    ):
        return False

    num_groups = b_scales.shape[0]
    if num_groups != 1 and (
        size_k % num_groups != 0 or (size_k // num_groups) not in (32, 64, 128)
    ):
        return False

    is_8bit = b_q_type_id in (_QTYPE_FP8, _QTYPE_U8B128)
    pack_factor = 4 if is_8bit else 8
    if b_q_weight.shape != (size_k // 16, size_n * 16 // pack_factor):
        return False

    if b_q_type_id == _QTYPE_U4:
        if (
            b_zeros is None
            or b_zeros.dtype != torch.int32
            or b_zeros.device != device
            or not b_zeros.is_contiguous()
            or b_zeros.shape != (num_groups, size_n // 8)
        ):
            return False
    elif b_zeros is not None and b_zeros.numel() > 0:
        return False

    # Gate to high-bandwidth datacenter HBM GPUs (SM80 A100 & SM90+ H100/H200/B200):
    # on lower-bandwidth GDDR GPUs, dequant write traffic makes fused Marlin faster.
    dev_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    cc = current_platform.get_device_capability(dev_idx)
    if cc is None or not (cc == (8, 0) or cc.major >= 9):
        return False

    # Empirically calibrated crossover (8B & 70B qkv/gate_up/down layers):
    # SM90+ wins from M >= 768; SM80 wins from M >= 1280 (8-bit) / 1536 (4-bit).
    min_m = 768 if cc.major >= 9 else (1280 if is_8bit else 1536)
    return size_m >= min_m


@triton.jit
def _fp8_byte_to_scaled_float(u, scale_row_2d, IS_BF16: tl.constexpr):
    # Matches csrc/quantization/marlin/dequant.h bit-for-bit:
    # scales already have fp8_fused_exponent_bias folded in.
    shift: tl.constexpr = 4 if IS_BF16 else 7
    out_dtype: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.float16
    bits = ((u & 0x80) << 8) | ((u & 0x7F) << shift)
    return bits.to(tl.uint16).to(out_dtype, bitcast=True) * scale_row_2d


@triton.jit
def _marlin_dequant_8bit_kernel(
    w_ptr,  # int32 [K // 16, N * 4]
    scales_ptr,  # bf16/fp16 [num_groups, N]
    out_ptr,  # bf16/fp16 [K, N]
    stride_w_ktile: tl.int64,
    stride_s_g: tl.int64,
    stride_out_k: tl.int64,
    GROUP_SIZE: tl.constexpr,  # -1 for channel-wise, else 32/64/128
    IS_FP8: tl.constexpr,  # 1 = float8_e4m3fn, 0 = uint8b128
    IS_BF16: tl.constexpr,  # 1 = bfloat16 output, 0 = float16 output
    K_TILES_PER_CTA: tl.constexpr,
):
    pid_kt = tl.program_id(0)
    pid_nt = tl.program_id(1)

    n_base = pid_nt.to(tl.int64) * 64
    col = tl.arange(0, 64)  # [64]
    row_pair = tl.arange(0, 4)  # [4] -> tc_row = 0, 2, 4, 6

    # Bijection from (row_pair, col) -> int32 word offset in [0..255]:
    # warp_id = col // 16, half = (col % 16) // 8, tc_col = col % 8
    # th_id = tc_col * 4 + row_pair; w_off = th_id * 8 + warp_id * 2 + half
    warp_id = col >> 4
    half = (col >> 3) & 1
    tc_col = col & 7
    w_off = (
        (tc_col[None, :] * 4 + row_pair[:, None]) * 8
        + warp_id[None, :] * 2
        + half[None, :]
    )  # [4, 64]

    # Unpermutation indices within a 64-col chunk for Marlin scales.
    if GROUP_SIZE == -1:
        # scale_perm_single operates on 32-element blocks (involution).
        blk32 = col & 32
        c32 = col & 31
        s_perm_idx = blk32 + ((c32 & 7) >> 1) * 8 + (c32 >> 3) * 2 + (c32 & 1)
        scale_row = tl.load(scales_ptr + n_base + s_perm_idx)  # [64]
    else:
        # scale_perm is an 8x8 transpose inside each 64-element block.
        s_perm_idx = (col & 7) * 8 + (col >> 3)

    kt_start = pid_kt * K_TILES_PER_CTA
    w_ntile_base = pid_nt.to(tl.int64) * 256
    SINGLE_GROUP_PER_CTA: tl.constexpr = (GROUP_SIZE == -1) or (
        GROUP_SIZE >= K_TILES_PER_CTA * 16
    )

    if GROUP_SIZE != -1 and SINGLE_GROUP_PER_CTA:
        g_idx = (kt_start.to(tl.int64) * 16) // GROUP_SIZE
        scale_row = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_perm_idx)

    for i in tl.static_range(K_TILES_PER_CTA):
        kt = kt_start + i
        k_base = kt.to(tl.int64) * 16
        if GROUP_SIZE != -1 and not SINGLE_GROUP_PER_CTA:
            g_idx = k_base // GROUP_SIZE
            scale_row = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_perm_idx)

        q = tl.load(w_ptr + kt.to(tl.int64) * stride_w_ktile + w_ntile_base + w_off)

        # Marlin 8-bit pack_idx = [0, 2, 1, 3]:
        # byte 0 -> tc_row + 0, byte 1 -> tc_row + 8,
        # byte 2 -> tc_row + 1, byte 3 -> tc_row + 9
        u0 = q & 0xFF
        u2 = (q >> 8) & 0xFF
        u1 = (q >> 16) & 0xFF
        u3 = (q >> 24) & 0xFF

        if IS_FP8:
            s2d = scale_row[None, :]
            v0 = _fp8_byte_to_scaled_float(u0, s2d, IS_BF16)
            v1 = _fp8_byte_to_scaled_float(u1, s2d, IS_BF16)
            v2 = _fp8_byte_to_scaled_float(u2, s2d, IS_BF16)
            v3 = _fp8_byte_to_scaled_float(u3, s2d, IS_BF16)
        else:
            out_dtype = tl.bfloat16 if IS_BF16 else tl.float16
            s_f32 = scale_row.to(tl.float32)[None, :]
            v0 = ((u0.to(tl.float32) - 128.0) * s_f32).to(out_dtype)
            v1 = ((u1.to(tl.float32) - 128.0) * s_f32).to(out_dtype)
            v2 = ((u2.to(tl.float32) - 128.0) * s_f32).to(out_dtype)
            v3 = ((u3.to(tl.float32) - 128.0) * s_f32).to(out_dtype)

        # 4 coalesced [4, 64] stores (each 64-elem row is a 128B cache line).
        r0 = (k_base + row_pair * 2)[:, None] * stride_out_k + (n_base + col[None, :])
        tl.store(out_ptr + r0, v0)
        tl.store(out_ptr + r0 + stride_out_k, v1)
        tl.store(out_ptr + r0 + 8 * stride_out_k, v2)
        tl.store(out_ptr + r0 + 9 * stride_out_k, v3)


@triton.jit
def _interleave_4bit_cols(c0, c1):
    # Merge [16, 8] (col0) & [16, 8] (col1) -> [16, 2, 8] -> [4, 64]
    # so every 64-elem store is a single 128B coalesced cache line.
    return tl.reshape(
        tl.trans(tl.join(tl.reshape(c0, (16, 8)), tl.reshape(c1, (16, 8))), 0, 2, 1),
        (4, 64),
    )


@triton.jit(do_not_specialize=["stride_z_g"])
def _marlin_dequant_4bit_kernel(
    w_ptr,  # int32 [K // 16, N * 2]
    scales_ptr,  # bf16/fp16 [num_groups, N]
    zeros_ptr,  # int32 [num_groups, N // 8] (only used when HAS_ZP=1)
    out_ptr,  # bf16/fp16 [K, N]
    stride_w_ktile: tl.int64,
    stride_s_g: tl.int64,
    stride_z_g: tl.int64,
    stride_out_k: tl.int64,
    GROUP_SIZE: tl.constexpr,  # -1 for channel-wise, else 32/64/128
    HAS_ZP: tl.constexpr,  # 0 = uint4b8 (zp=8), 1 = uint4 with zeros_ptr
    IS_BF16: tl.constexpr,
    K_TILES_PER_CTA: tl.constexpr,
):
    pid_kt = tl.program_id(0)
    pid_nt = tl.program_id(1)

    n_base = pid_nt.to(tl.int64) * 64
    row_pair = tl.arange(0, 4)  # [4] -> tc_row = 0, 2, 4, 6
    col32 = tl.arange(0, 32)  # [32] -> (warp_id in 0..3, tc_col in 0..7)
    warp_id = col32 >> 3  # [32]
    tc_col = col32 & 7  # [32]
    # Output columns for col0 (warp*16 + tc_col) and col1 (col0 + 8):
    col0 = warp_id * 16 + tc_col  # [32]
    col1 = col0 + 8  # [32]

    # Bijection from (row_pair, col32) -> int32 word offset in [0..127]:
    # th_id = tc_col * 4 + row_pair; w_off = th_id * 4 + warp_id
    w_off = (tc_col[None, :] * 4 + row_pair[:, None]) * 4 + warp_id[None, :]  # [4, 32]

    # Scale unperm indices for col0 and col1:
    if GROUP_SIZE == -1:
        b0 = col0 & 32
        c0 = col0 & 31
        s_idx0 = b0 + ((c0 & 7) >> 1) * 8 + (c0 >> 3) * 2 + (c0 & 1)
        b1 = col1 & 32
        c1 = col1 & 31
        s_idx1 = b1 + ((c1 & 7) >> 1) * 8 + (c1 >> 3) * 2 + (c1 & 1)
        s0 = tl.load(scales_ptr + n_base + s_idx0).to(tl.float32)  # [32]
        s1 = tl.load(scales_ptr + n_base + s_idx1).to(tl.float32)  # [32]
    else:
        s_idx0 = (col0 & 7) * 8 + (col0 >> 3)
        s_idx1 = (col1 & 7) * 8 + (col1 >> 3)

    if HAS_ZP:
        # marlin_zero_points: scale_perm + interleave [0,2,4,6,1,3,5,7], 8/int32
        z_word0 = col0 & 7
        z_elem0 = col0 >> 3
        z_shift0 = ((z_elem0 & 1) * 4 + (z_elem0 >> 1)) * 4
        z_word1 = col1 & 7
        z_elem1 = col1 >> 3
        z_shift1 = ((z_elem1 & 1) * 4 + (z_elem1 >> 1)) * 4
        z_ntile_base = pid_nt.to(tl.int64) * 8

    out_dtype = tl.bfloat16 if IS_BF16 else tl.float16
    kt_start = pid_kt * K_TILES_PER_CTA
    w_ntile_base = pid_nt.to(tl.int64) * 128
    SINGLE_GROUP_PER_CTA: tl.constexpr = (GROUP_SIZE == -1) or (
        GROUP_SIZE >= K_TILES_PER_CTA * 16
    )

    if GROUP_SIZE != -1 and SINGLE_GROUP_PER_CTA:
        g_idx = (kt_start.to(tl.int64) * 16) // GROUP_SIZE
        s0 = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_idx0).to(tl.float32)
        s1 = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_idx1).to(tl.float32)
    if HAS_ZP and SINGLE_GROUP_PER_CTA:
        zg = 0 if GROUP_SIZE == -1 else ((kt_start.to(tl.int64) * 16) // GROUP_SIZE)
        zp0_w = tl.load(zeros_ptr + zg * stride_z_g + z_ntile_base + z_word0)
        zp1_w = tl.load(zeros_ptr + zg * stride_z_g + z_ntile_base + z_word1)
        zp0 = ((zp0_w >> z_shift0) & 0xF).to(tl.float32)[None, :]
        zp1 = ((zp1_w >> z_shift1) & 0xF).to(tl.float32)[None, :]
    elif not HAS_ZP:
        zp0 = 8.0
        zp1 = 8.0

    for i in tl.static_range(K_TILES_PER_CTA):
        kt = kt_start + i
        k_base = kt.to(tl.int64) * 16
        if GROUP_SIZE != -1 and not SINGLE_GROUP_PER_CTA:
            g_idx = k_base // GROUP_SIZE
            s0 = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_idx0).to(
                tl.float32
            )
            s1 = tl.load(scales_ptr + g_idx * stride_s_g + n_base + s_idx1).to(
                tl.float32
            )
        if HAS_ZP and not SINGLE_GROUP_PER_CTA:
            zg = k_base // GROUP_SIZE
            zp0_w = tl.load(zeros_ptr + zg * stride_z_g + z_ntile_base + z_word0)
            zp1_w = tl.load(zeros_ptr + zg * stride_z_g + z_ntile_base + z_word1)
            zp0 = ((zp0_w >> z_shift0) & 0xF).to(tl.float32)[None, :]
            zp1 = ((zp1_w >> z_shift1) & 0xF).to(tl.float32)[None, :]

        q = tl.load(w_ptr + kt.to(tl.int64) * stride_w_ktile + w_ntile_base + w_off)

        # Marlin 4-bit pack_idx = [0, 2, 4, 6, 1, 3, 5, 7]:
        # nib 0 -> (tc_row+0, col0), nib 1 -> (tc_row+8, col0),
        # nib 2 -> (tc_row+0, col1), nib 3 -> (tc_row+8, col1),
        # nib 4 -> (tc_row+1, col0), nib 5 -> (tc_row+9, col0),
        # nib 6 -> (tc_row+1, col1), nib 7 -> (tc_row+9, col1).
        s0_2d = s0[None, :]
        s1_2d = s1[None, :]
        c0_r0 = (((q & 0xF).to(tl.float32) - zp0) * s0_2d).to(out_dtype)
        c0_r8 = ((((q >> 4) & 0xF).to(tl.float32) - zp0) * s0_2d).to(out_dtype)
        c1_r0 = ((((q >> 8) & 0xF).to(tl.float32) - zp1) * s1_2d).to(out_dtype)
        c1_r8 = ((((q >> 12) & 0xF).to(tl.float32) - zp1) * s1_2d).to(out_dtype)
        c0_r1 = ((((q >> 16) & 0xF).to(tl.float32) - zp0) * s0_2d).to(out_dtype)
        c0_r9 = ((((q >> 20) & 0xF).to(tl.float32) - zp0) * s0_2d).to(out_dtype)
        c1_r1 = ((((q >> 24) & 0xF).to(tl.float32) - zp1) * s1_2d).to(out_dtype)
        c1_r9 = ((((q >> 28) & 0xF).to(tl.float32) - zp1) * s1_2d).to(out_dtype)

        v_r0 = _interleave_4bit_cols(c0_r0, c1_r0)
        v_r1 = _interleave_4bit_cols(c0_r1, c1_r1)
        v_r8 = _interleave_4bit_cols(c0_r8, c1_r8)
        v_r9 = _interleave_4bit_cols(c0_r9, c1_r9)

        col64 = tl.arange(0, 64)
        r0 = (k_base + row_pair * 2)[:, None] * stride_out_k + (n_base + col64[None, :])
        tl.store(out_ptr + r0, v_r0)
        tl.store(out_ptr + r0 + stride_out_k, v_r1)
        tl.store(out_ptr + r0 + 8 * stride_out_k, v_r8)
        tl.store(out_ptr + r0 + 9 * stride_out_k, v_r9)


def marlin_dequant(
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_zeros: torch.Tensor | None,
    b_q_type_id: int,
    size_k: int,
    size_n: int,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize Marlin-repacked weights into a [size_k, size_n] tensor."""
    if out is None:
        out = torch.empty((size_k, size_n), device=b_q_weight.device, dtype=out_dtype)

    num_groups = b_scales.shape[0]
    group_size = -1 if num_groups == 1 else size_k // num_groups
    is_bf16 = 1 if out_dtype == torch.bfloat16 else 0

    k_tiles_per_cta = 4
    assert size_k % (k_tiles_per_cta * 16) == 0 and size_n % 64 == 0
    grid = (size_k // (k_tiles_per_cta * 16), size_n // 64)

    if b_q_type_id in (_QTYPE_FP8, _QTYPE_U8B128):
        _marlin_dequant_8bit_kernel[grid](
            b_q_weight,
            b_scales,
            out,
            b_q_weight.stride(0),
            b_scales.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
            IS_FP8=1 if b_q_type_id == _QTYPE_FP8 else 0,
            IS_BF16=is_bf16,
            K_TILES_PER_CTA=k_tiles_per_cta,
            num_warps=4,
            num_stages=2,
        )
    else:
        has_zp = 1 if b_q_type_id == _QTYPE_U4 else 0
        zeros_arg = b_zeros if has_zp else b_q_weight
        stride_z_g = b_zeros.stride(0) if has_zp and b_zeros is not None else 0
        _marlin_dequant_4bit_kernel[grid](
            b_q_weight,
            b_scales,
            zeros_arg,
            out,
            b_q_weight.stride(0),
            b_scales.stride(0),
            stride_z_g,
            out.stride(0),
            GROUP_SIZE=group_size,
            HAS_ZP=has_zp,
            IS_BF16=is_bf16,
            K_TILES_PER_CTA=k_tiles_per_cta,
            num_warps=4,
            num_stages=2,
        )
    return out


def marlin_dequant_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_zeros: torch.Tensor | None,
    b_q_type_id: int,
    size_m: int,
    size_n: int,
    size_k: int,
) -> torch.Tensor | None:
    """Dequantize Marlin weights into bounded WorkspaceManager scratch + cuBLAS."""
    raw_n = _MAX_DEQUANT_SCRATCH_BYTES // (size_k * a.element_size())
    align = 256 if raw_n >= 256 else 64
    chunk_n = min(size_n, max(64, (raw_n // align) * align))

    if is_workspace_manager_initialized():
        try:
            (w_buf,) = current_workspace_manager().get_simultaneous(
                ((size_k, chunk_n), a.dtype)
            )
        except AssertionError:
            # WorkspaceManager is locked at a smaller capacity than the scratch
            # chunk: fall back to marlin_gemm rather than allocating outside it.
            return None
    else:
        w_buf = torch.empty((size_k, chunk_n), device=a.device, dtype=a.dtype)

    # Inverse of marlin_permute_bias (scale_perm_single is a 4x4 pair transpose
    # within each 32-element block): pure reshape+transpose, zero index tensor.
    bias_unperm = (
        b_bias.reshape(-1, 4, 4, 2).transpose(1, 2).reshape(size_n)
        if b_bias is not None
        else None
    )

    if chunk_n == size_n:
        marlin_dequant(
            b_q_weight=b_q_weight,
            b_scales=b_scales,
            b_zeros=b_zeros,
            b_q_type_id=b_q_type_id,
            size_k=size_k,
            size_n=size_n,
            out_dtype=a.dtype,
            out=w_buf,
        )
        if bias_unperm is not None:
            return torch.addmm(bias_unperm, a, w_buf)
        return torch.mm(a, w_buf)

    out = torch.empty((size_m, size_n), device=a.device, dtype=a.dtype)
    is_8bit = b_q_type_id in (_QTYPE_FP8, _QTYPE_U8B128)
    w_cols_per_n = 4 if is_8bit else 2
    has_zp = b_q_type_id == _QTYPE_U4

    for n0 in range(0, size_n, chunk_n):
        cn = min(chunk_n, size_n - n0)
        w_deq = (
            w_buf if cn == chunk_n else w_buf.view(-1)[: size_k * cn].view(size_k, cn)
        )
        marlin_dequant(
            b_q_weight=b_q_weight[:, n0 * w_cols_per_n : (n0 + cn) * w_cols_per_n],
            b_scales=b_scales[:, n0 : n0 + cn],
            b_zeros=b_zeros[:, n0 // 8 : (n0 + cn) // 8]
            if has_zp and b_zeros is not None
            else None,
            b_q_type_id=b_q_type_id,
            size_k=size_k,
            size_n=cn,
            out_dtype=a.dtype,
            out=w_deq,
        )
        out_slice = out[:, n0 : n0 + cn]
        if bias_unperm is not None:
            torch.addmm(bias_unperm[n0 : n0 + cn], a, w_deq, out=out_slice)
        else:
            torch.mm(a, w_deq, out=out_slice)
    return out
