# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper small-batch linear, SwiGLU, and grouped GDN projection kernels.

Purpose and Design
------------------
On Hopper SM90 BF16 decode and short-prefill shapes:
1. ``fc1_swiglu`` fuses ``gate_up`` projection (``[rows, 4096] -> [rows, 24576]``)
   with ``SiLU(gate) * up`` into a single Triton kernel for ``rows <= 32``
   (matching separate BF16 ``F.linear`` + SwiGLU rounding), and uses dense
   ``F.linear`` + 1-kernel Triton ``swiglu`` above 32 rows.
2. ``grouped_gdn_in_proj`` fuses the three stream-routed GDN input projections
   (``stream 0 -> [0:6208]``, ``stream 1 -> [6208:8256]``,
   ``stream 2 -> [8256:12352]``) into a single Triton kernel for ``rows <= 64``
   (using Hopper 2D TMA weight descriptors during CUDA Graph capture at
   ``32 <= rows <= 64``).
3. ``bmm_linear`` splits wide-K output channels into ``groups`` batched full-K
   GEMMs for small row counts, avoiding cuBLAS small-M split-K reduction kernels
   while preserving bit-exact full-K FP32 accumulation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_IS_HOPPER: dict[int, bool] = {}


def is_hopper_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index or 0
    val = _IS_HOPPER.get(idx)
    if val is None:
        major, _ = torch.cuda.get_device_capability(idx)
        val = major == 9
        _IS_HOPPER[idx] = val
    return val


@triton.jit
def _swiglu_kernel(
    packed_ptr,
    out_ptr,
    elements,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = idx // WIDTH
    col = idx % WIDTH
    mask = idx < elements
    gate = tl.load(packed_ptr + row * (2 * WIDTH) + col, mask, 0.0).to(
        tl.float32
    )
    up = tl.load(packed_ptr + row * (2 * WIDTH) + WIDTH + col, mask, 0.0).to(
        tl.float32
    )
    val = (gate * tl.sigmoid(gate)) * up
    tl.store(out_ptr + idx, val, mask)


def swiglu(packed: torch.Tensor) -> torch.Tensor:
    packed = packed.contiguous()
    width = packed.shape[-1] // 2
    out = torch.empty(
        (*packed.shape[:-1], width), device=packed.device, dtype=packed.dtype
    )
    n = out.numel()
    if n > 0:
        _swiglu_kernel[(triton.cdiv(n, 1024),)](
            packed,
            out,
            n,
            WIDTH=width,
            BLOCK=1024,
            num_warps=4,
            enable_fp_fusion=True,
        )
    return out


@triton.jit(do_not_specialize=["rows"])
def _gate_up_swiglu_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    FEATURES: tl.constexpr,
    WIDTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    tile = tl.program_id(1) * BN
    lane = tl.arange(0, 2 * BN)
    col = tile + lane % BN + (lane // BN) * WIDTH
    inner = tl.arange(0, BK)
    acc = tl.full((BM, 2 * BN), 0.0, tl.float32)
    for blk in range(FEATURES // BK):
        k = blk * BK + inner
        val = tl.load(
            x_ptr + row[:, None] * FEATURES + k[None, :],
            row[:, None] < rows,
            0.0,
        )
        coeff = tl.load(w_ptr + col[None, :] * FEATURES + k[:, None])
        acc = tl.dot(val, coeff, acc)
    gate, up = tl.split(tl.permute(tl.reshape(acc, (BM, 2, BN)), (0, 2, 1)))
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    res = (gate * tl.sigmoid(gate)) * up
    tl.store(
        out_ptr + row[:, None] * WIDTH + tile + tl.arange(0, BN)[None, :],
        res,
        row[:, None] < rows,
    )


def fc1_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows, features = x.shape
    if (
        0 < rows <= 32
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape == (24576, 4096)
        and features == 4096
        and weight.is_contiguous()
        and is_hopper_device(x.device)
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        width = 12288
        bm = 16 if rows <= 16 else 32
        bn, bk = 32, 128
        out = x.new_empty((rows, width))
        _gate_up_swiglu_kernel[(triton.cdiv(rows, bm), width // bn)](
            x_c,
            weight,
            out,
            rows,
            FEATURES=4096,
            WIDTH=width,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
        return out
    return swiglu(F.linear(x, weight))


def bmm_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    w_bmm_t: torch.Tensor | None,
    groups: int,
    max_bmm_rows: int,
) -> torch.Tensor:
    rows = x.shape[0]
    if (
        w_bmm_t is not None
        and 0 < rows <= max_bmm_rows
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and is_hopper_device(x.device)
    ):
        width = weight.shape[0]
        group_width = width // groups
        out = x.new_empty((rows, width))
        x_c = x if x.is_contiguous() else x.contiguous()
        torch.bmm(
            x_c.expand(groups, -1, -1),
            w_bmm_t,
            out=out.view(rows, groups, group_width).transpose(0, 1),
        )
        return out
    return F.linear(x, weight)


@triton.jit
def _gdn_grouped_proj_kernel(
    s0_ptr,
    s1_ptr,
    s2_ptr,
    w_ptr,
    out_ptr,
    rows,
    stride_s0,
    stride_s1,
    stride_s2,
    CK: tl.constexpr,
    TOTAL_N: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    nt = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    if nt < T0:
        x_ptr = s0_ptr
        sx = stride_s0
    elif nt < T1:
        x_ptr = s1_ptr
        sx = stride_s1
    else:
        x_ptr = s2_ptr
        sx = stride_s2
    col = nt * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(CK // BK):
        k = i * BK + tl.arange(0, BK)
        xx = tl.load(
            x_ptr + m[:, None].to(tl.int64) * sx + k[None, :],
            m[:, None] < rows,
            0.0,
        )
        ww = tl.load(w_ptr + col[None, :].to(tl.int64) * CK + k[:, None])
        acc = tl.dot(xx, ww, acc)
    tl.store(
        out_ptr + m[:, None].to(tl.int64) * TOTAL_N + col[None, :],
        acc,
        m[:, None] < rows,
    )


@triton.jit
def _gdn_grouped_proj_tma_kernel(
    w_desc,
    s0_ptr,
    s1_ptr,
    s2_ptr,
    out_ptr,
    rows,
    stride_s0,
    stride_s1,
    stride_s2,
    CK: tl.constexpr,
    TOTAL_N: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    nt = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    if nt < T0:
        x_ptr = s0_ptr
        sx = stride_s0
    elif nt < T1:
        x_ptr = s1_ptr
        sx = stride_s1
    else:
        x_ptr = s2_ptr
        sx = stride_s2
    row0 = nt * BN
    col = row0 + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(CK // BK):
        k = i * BK + tl.arange(0, BK)
        xx = tl.load(
            x_ptr + m[:, None].to(tl.int64) * sx + k[None, :],
            m[:, None] < rows,
            0.0,
        )
        ww = tl.trans(w_desc.load([row0, i * BK]))
        acc = tl.dot(xx, ww, acc)
    tl.store(
        out_ptr + m[:, None].to(tl.int64) * TOTAL_N + col[None, :],
        acc,
        m[:, None] < rows,
    )


def grouped_gdn_in_proj(
    streams: torch.Tensor,
    packed_weight: torch.Tensor,
    q_end: int,
    k_end: int,
    total_width: int,
) -> torch.Tensor | None:
    rows, hidden = streams.shape[1], streams.shape[2]
    if not (
        0 < rows <= 64
        and hidden == 4096
        and (q_end, k_end, total_width) == (6208, 8256, 12352)
        and streams.dtype == torch.bfloat16
        and packed_weight.dtype == torch.bfloat16
        and streams.stride(-1) == 1
        and packed_weight.is_contiguous()
        and is_hopper_device(streams.device)
    ):
        return None

    s0, s1, s2 = streams[0], streams[1], streams[2]
    out = streams.new_empty((rows, total_width))
    capturing = torch.cuda.is_current_stream_capturing()
    use_tma = 32 <= rows <= 64 and capturing and packed_weight.data_ptr() % 16 == 0
    if use_tma:
        from triton.tools.tensor_descriptor import TensorDescriptor

        bm, bn, bk, warps, stages = 64, 64, 128, 4, 4
        w_desc = TensorDescriptor.from_tensor(packed_weight, [bn, bk])
        grid = (total_width // bn, triton.cdiv(rows, bm))
        _gdn_grouped_proj_tma_kernel[grid](
            w_desc,
            s0,
            s1,
            s2,
            out,
            rows,
            s0.stride(0),
            s1.stride(0),
            s2.stride(0),
            CK=4096,
            TOTAL_N=12352,
            T0=q_end // bn,
            T1=k_end // bn,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=warps,
            num_stages=stages,
        )
        return out

    if rows <= 16:
        bm = 8 if rows <= 8 else 16
        bn = 32
    else:
        bm = 32
        bn = 64
    bk, stages = 128, 4
    grid = (total_width // bn, triton.cdiv(rows, bm))
    _gdn_grouped_proj_kernel[grid](
        s0,
        s1,
        s2,
        packed_weight,
        out,
        rows,
        s0.stride(0),
        s1.stride(0),
        s2.stride(0),
        CK=4096,
        TOTAL_N=12352,
        T0=q_end // bn,
        T1=k_end // bn,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=4,
        num_stages=stages,
    )
    return out


@triton.jit(do_not_specialize=["M"])
def _gated_rmsnorm_inplace_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    stride_x_row,
    stride_z_row,
    M,
    eps,
    N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    row_start = tl.program_id(0) * ROWS_PER_BLOCK
    group = tl.program_id(1)
    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, N)
    row_mask = rows[:, None] < M
    col_off = group * N + cols[None, :]
    x_ptrs = x_ptr + rows[:, None].to(tl.int64) * stride_x_row + col_off
    z_ptrs = z_ptr + rows[:, None].to(tl.int64) * stride_z_row + col_off
    x = tl.load(x_ptrs, mask=row_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    z = tl.load(z_ptrs, mask=row_mask, other=0.0).to(tl.float32)
    y = (x * rstd[:, None] * w[None, :]) * (z * tl.sigmoid(z))
    tl.store(x_ptrs, y, mask=row_mask)


def gated_rmsnorm_inplace(
    x: torch.Tensor,
    z: torch.Tensor,
    weight_1d: torch.Tensor,
    eps: float,
    group_size: int,
) -> bool:
    m, total_n = x.shape
    if (
        m <= 0
        or group_size != 128
        or total_n % 128 != 0
        or weight_1d.shape != (128,)
        or x.stride(-1) != 1
        or z.stride(-1) != 1
        or weight_1d.stride(-1) != 1
    ):
        return False
    ngroups = total_n // 128
    rpb = 1 if m <= 264 else 4
    _gated_rmsnorm_inplace_kernel[(triton.cdiv(m, rpb), ngroups)](
        x,
        z,
        weight_1d,
        x.stride(0),
        z.stride(0),
        m,
        eps,
        N=128,
        ROWS_PER_BLOCK=rpb,
        num_warps=1,
    )
    return True


def _ncp_fc1_swiglu_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return fc1_swiglu(x, weight)


def _ncp_fc1_swiglu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


direct_register_custom_op(
    op_name="ncp_fc1_swiglu",
    op_func=_ncp_fc1_swiglu_op,
    mutates_args=[],
    fake_impl=_ncp_fc1_swiglu_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


def _ncp_bmm_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    w_bmm_t: torch.Tensor,
    groups: int,
    max_bmm_rows: int,
) -> torch.Tensor:
    return bmm_linear(x, weight, w_bmm_t, groups, max_bmm_rows)


def _ncp_bmm_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    w_bmm_t: torch.Tensor,
    groups: int,
    max_bmm_rows: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="ncp_bmm_linear",
    op_func=_ncp_bmm_linear_op,
    mutates_args=[],
    fake_impl=_ncp_bmm_linear_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)
