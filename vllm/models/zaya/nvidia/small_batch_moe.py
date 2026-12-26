# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's top-1 FP8 experts for small calls on Hopper (`SmallBatchExperts`).

With few rows, DeepGEMM's grouped GEMMs spend most of their time on routing,
tile setup and separate activation launches rather than on reading the selected
experts' weights. Up to `SmallBatchExperts.GEMV_MAX_ROWS` rows, each row runs a
gate/up GEMV with the SiLU-and-mul fused in, then its down GEMV weighted by the
router (`small_batch_moe`). Above, each expert's rows run as tiles of
`w @ x^T`, so the weight rows fill the MMA's M side however few rows an expert
has (`grouped_small_moe`). Rows with a zero router weight are skipped and get a
zero output.

The weights are the FusedMoE's DeepGEMM experts: E4M3 `[E, N, K]`, row-major,
gate rows first in `w13`, with FP32 `[E, N / 128, K / 128]` block scales. The
input is the post-attention norm's E4M3 rows with FP32 scales per 128 columns.
"""

import torch

from vllm.triton_utils import tl, triton

from .common import _LAUNCH_PDL, _PDL
from .routing import _precomputed_routing


@triton.jit
def _gemv(
    w_ptr,
    rows,
    stride_wn,
    x_ptr,
    x_s,
    s_ptr,
    stride_sk,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """`w[rows] @ x` over all K columns, with the 128x128 block scales of these
    rows (`s_ptr`, one 128-row block) and the per-128 scales `x_s` of x."""
    NUM_KB: tl.constexpr = K // 128
    k = tl.arange(0, K)
    w = tl.load(w_ptr + rows[:, None] * stride_wn + k[None, :])
    p = w.to(tl.float32) * (tl.load(x_ptr + k).to(tl.float32) * x_s)[None, :]
    p = tl.sum(tl.reshape(p, [BLOCK_N, NUM_KB, 128]), 2)
    p *= tl.load(s_ptr + tl.arange(0, NUM_KB) * stride_sk)[None, :]
    return tl.sum(p, 1)


@triton.jit
def _gate_up_kernel(
    x_ptr,
    x_scale_ptr,
    w_ptr,
    w_scale_ptr,
    ids_ptr,
    weights_ptr,
    out_ptr,
    stride_x,
    stride_x_scale,
    stride_x_scale_k,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_sk,
    INTER: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    up = tl.zeros([BLOCK_N], tl.float32)
    gate = tl.zeros([BLOCK_N], tl.float32)
    if tl.load(weights_ptr + row) != 0:
        expert = tl.load(ids_ptr + row).to(tl.int64)
        w = w_ptr + expert * stride_we
        x = x_ptr + row * stride_x
        k = tl.arange(0, K)
        x_s = tl.load(x_scale_ptr + row * stride_x_scale + k // 128 * stride_x_scale_k)
        s = w_scale_ptr + expert * stride_se
        up_s = s + ((n0 + INTER) // 128) * stride_sn
        gate_s = s + (n0 // 128) * stride_sn
        up = _gemv(w, n + INTER, stride_wn, x, x_s, up_s, stride_sk, K, BLOCK_N)
        gate = _gemv(w, n, stride_wn, x, x_s, gate_s, stride_sk, K, BLOCK_N)
    out = gate / (1.0 + tl.exp(-gate)) * up
    tl.store(out_ptr + row * INTER + n, out)


@triton.jit
def _down_kernel(
    h_ptr,
    w_ptr,
    w_scale_ptr,
    ids_ptr,
    weights_ptr,
    out_ptr,
    stride_out,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_sk,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_N], tl.float32)
    weight = tl.load(weights_ptr + row).to(tl.float32)
    if weight != 0:
        expert = tl.load(ids_ptr + row).to(tl.int64)
        w = w_ptr + expert * stride_we
        s = w_scale_ptr + expert * stride_se + (n0 // 128) * stride_sn
        h = h_ptr + row * INTER
        acc = weight * _gemv(w, n, stride_wn, h, 1.0, s, stride_sk, INTER, BLOCK_N)
    tl.store(out_ptr + row * stride_out + n, acc.to(out_ptr.dtype.element_ty))


def small_batch_moe(
    output: torch.Tensor,
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    block_n: int = 8,
) -> torch.Tensor:
    """The experts of `x` `[M, K]` into `output` as two GEMVs per row."""
    num_rows, hidden = x.shape
    inter = w2.shape[2]
    h = torch.empty(num_rows, inter, dtype=torch.float32, device=x.device)
    _gate_up_kernel[(num_rows, inter // block_n)](
        x,
        x_scale,
        w13,
        w13_scale,
        ids,
        weights,
        h,
        x.stride(0),
        *x_scale.stride(),
        w13.stride(0),
        w13.stride(1),
        *w13_scale.stride(),
        INTER=inter,
        K=hidden,
        BLOCK_N=block_n,
        USE_PDL=_PDL,
        num_warps=8,
        **_LAUNCH_PDL,
    )
    _down_kernel[(num_rows, hidden // block_n)](
        h,
        w2,
        w2_scale,
        ids,
        weights,
        output,
        output.stride(0),
        w2.stride(0),
        w2.stride(1),
        *w2_scale.stride(),
        INTER=inter,
        BLOCK_N=block_n,
        USE_PDL=_PDL,
        num_warps=8,
        **_LAUNCH_PDL,
    )
    return output


@triton.jit
def _route_kernel(
    ids_ptr,
    weights_ptr,
    rows_ptr,
    counts_ptr,
    out_ptr,
    stride_out,
    num_rows,
    E: tl.constexpr,
    HIDDEN: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Program `e < E` lists expert `e`'s rows with a nonzero weight; the
    others zero the output of skipped (zero-weight) rows, `BLOCK` each."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    e = tl.program_id(0)
    if e < E:
        m = tl.arange(0, PAD)
        in_range = m < num_rows
        hit = in_range & (tl.load(ids_ptr + m, mask=in_range, other=-1) == e)
        hit = hit & (tl.load(weights_ptr + m, mask=in_range, other=0.0) != 0)
        slot = tl.cumsum(hit.to(tl.int32), 0) - 1
        tl.store(rows_ptr + e * PAD + slot, m, mask=hit)
        tl.store(counts_ptr + e, tl.sum(hit.to(tl.int32), 0))
    else:
        t = (e - E) * BLOCK + tl.arange(0, BLOCK)
        weight = tl.load(weights_ptr + t, mask=t < num_rows, other=1.0)
        h = tl.arange(0, HIDDEN)
        skipped = (weight == 0)[:, None]
        zeros = tl.zeros([BLOCK, HIDDEN], out_ptr.dtype.element_ty)
        tl.store(out_ptr + t[:, None] * stride_out + h[None, :], zeros, mask=skipped)


# Up to this many rows (single-request single-forward decode: 8 verify + 16 canvas
# rows) the tiles are the grid's second axis, so the few occupied tiles take the
# lowest program ids and one SM each, and build their rows from the routing
# without `_route_kernel`'s launch. Bit-identical; faster at 24 rows.
LOW_ROW_PAIRS = 24


@triton.jit
def _tile(
    counts_ptr,
    rows_ptr,
    num_rows,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    PAD: tl.constexpr,
    BM: tl.constexpr,
    LOW_ROW: tl.constexpr,
):
    """(expert, rows, valid) of this program's tile of `BM` rows of one expert;
    expert `E` (none) past the last tile. LOW_ROW: the tile is the grid's second
    axis, and `counts_ptr` and `rows_ptr` are the routing (ids, weights) instead
    of `_route_kernel`'s lists."""
    tile = tl.program_id(1) if LOW_ROW else tl.program_id(0)
    experts = tl.arange(0, E_PAD)
    if LOW_ROW:
        m = tl.arange(0, PAD)
        in_range = m < num_rows
        ids = tl.load(counts_ptr + m, mask=in_range, other=-1)
        live = in_range & (tl.load(rows_ptr + m, mask=in_range, other=0.0) != 0)
        ids = tl.where(live, ids, -1)
        counts = tl.sum((ids[None, :] == experts[:, None]).to(tl.int32), 1)
    else:
        counts = tl.load(counts_ptr + experts, mask=experts < E, other=0)
    tiles = tl.cdiv(counts, BM)
    end = tl.cumsum(tiles, 0)
    e = tl.minimum(tl.sum((end <= tile).to(tl.int32), 0), E)
    first = tl.sum(tl.where(experts == e, end - tiles, 0), 0)
    count = tl.sum(tl.where(experts == e, counts, 0), 0)
    r = (tile - first) * BM + tl.arange(0, BM)
    valid = r < count
    if LOW_ROW:
        # The r-th live row of expert e, in row order (as `_route_kernel`)
        hit = ids == e
        slot = tl.cumsum(hit.to(tl.int32), 0) - 1
        match = hit[None, :] & (slot[None, :] == r[:, None])
        rows = tl.sum(tl.where(match, m[None, :], 0), 1)
    else:
        rows = tl.load(rows_ptr + e * PAD + r, mask=valid & (e < E), other=0)
    return e, rows, valid


@triton.jit
def _grouped_gate_up_kernel(
    x_ptr,
    x_scale_ptr,
    w_ptr,
    w_scale_ptr,
    counts_ptr,
    rows_ptr,
    num_rows,
    h_ptr,
    h_scale_ptr,
    stride_x,
    stride_x_scale,
    stride_x_scale_k,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_sk,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    PAD: tl.constexpr,
    INTER: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    LOW_ROW: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One expert's `BM` rows x 128 intermediate columns: gate and up as
    `w @ x^T` (weights fill the MMA's M), then SiLU-and-mul, quantized to FP8
    with one scale per row (the 128 columns are one block of the down GEMM)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    e, rows, valid = _tile(counts_ptr, rows_ptr, num_rows, E, E_PAD, PAD, BM, LOW_ROW)
    if e < E:
        n0 = (tl.program_id(0) if LOW_ROW else tl.program_id(1)) * 128
        n = n0 + tl.arange(0, 128)
        k = tl.arange(0, 128)
        w = w_ptr + e.to(tl.int64) * stride_we + k[None, :]
        w_up = w + (n + INTER)[:, None] * stride_wn
        w_gate = w + n[:, None] * stride_wn
        s = w_scale_ptr + e * stride_se
        s_up = s + ((n0 + INTER) // 128) * stride_sn
        s_gate = s + (n0 // 128) * stride_sn
        x = x_ptr + rows.to(tl.int64)[:, None] * stride_x + k[None, :]
        x_s = x_scale_ptr + rows * stride_x_scale
        up = tl.zeros([128, BM], tl.float32)
        gate = tl.zeros([128, BM], tl.float32)
        for kb in tl.range(0, K // 128, num_stages=NUM_STAGES):
            xt = tl.trans(tl.load(x + kb * 128, mask=valid[:, None], other=0.0))
            xs = tl.load(x_s + kb * stride_x_scale_k, mask=valid, other=0.0)
            p_up = tl.dot(tl.load(w_up + kb * 128), xt)
            p_gate = tl.dot(tl.load(w_gate + kb * 128), xt)
            up += p_up * (tl.load(s_up + kb * stride_sk) * xs)[None, :]
            gate += p_gate * (tl.load(s_gate + kb * stride_sk) * xs)[None, :]
        h = gate / (1.0 + tl.exp(-gate)) * up
        h_scale = tl.maximum(tl.max(tl.abs(h), 0), 1e-10) / 448.0
        hq = (h / h_scale[None, :]).to(h_ptr.dtype.element_ty)
        tl.store(h_ptr + rows[None, :] * INTER + n[:, None], hq, mask=valid[None, :])
        tl.store(h_scale_ptr + rows * (INTER // 128) + n0 // 128, h_scale, mask=valid)


@triton.jit
def _grouped_down_kernel(
    h_ptr,
    h_scale_ptr,
    w_ptr,
    w_scale_ptr,
    counts_ptr,
    rows_ptr,
    num_rows,
    weights_ptr,
    out_ptr,
    stride_out,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    stride_sk,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    PAD: tl.constexpr,
    INTER: tl.constexpr,
    BM: tl.constexpr,
    LOW_ROW: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """One expert's `BM` rows x 128 output columns, scaled by the router
    weight. LOW_ROW: the last tile, never occupied, zeroes these columns of the
    skipped (zero-weight) rows, which `_route_kernel` zeroes otherwise."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    e, rows, valid = _tile(counts_ptr, rows_ptr, num_rows, E, E_PAD, PAD, BM, LOW_ROW)
    if e < E:
        n0 = (tl.program_id(0) if LOW_ROW else tl.program_id(1)) * 128
        n = n0 + tl.arange(0, 128)
        k = tl.arange(0, 128)
        w = w_ptr + e.to(tl.int64) * stride_we + n[:, None] * stride_wn + k[None, :]
        s = w_scale_ptr + e * stride_se + (n0 // 128) * stride_sn
        h = h_ptr + rows.to(tl.int64)[:, None] * INTER + k[None, :]
        h_s = h_scale_ptr + rows * (INTER // 128)
        acc = tl.zeros([128, BM], tl.float32)
        for kb in tl.range(0, INTER // 128, num_stages=NUM_STAGES):
            ht = tl.trans(tl.load(h + kb * 128, mask=valid[:, None], other=0.0))
            hs = tl.load(h_s + kb, mask=valid, other=0.0)
            p = tl.dot(tl.load(w + kb * 128), ht)
            acc += p * (tl.load(s + kb * stride_sk) * hs)[None, :]
        acc *= tl.load(weights_ptr + rows, mask=valid, other=0.0)[None, :]
        out = out_ptr + rows[None, :] * stride_out + n[:, None]
        tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=valid[None, :])
    if LOW_ROW:  # noqa: SIM102 (a constexpr branch)
        if tl.program_id(1) == tl.num_programs(1) - 1:
            t = tl.arange(0, PAD)
            n = tl.program_id(0) * 128 + tl.arange(0, 128)
            weight = tl.load(weights_ptr + t, mask=t < num_rows, other=1.0)
            skipped = (weight == 0)[:, None]
            zeros = tl.zeros([PAD, 128], out_ptr.dtype.element_ty)
            tl.store(
                out_ptr + t[:, None] * stride_out + n[None, :], zeros, mask=skipped
            )


def grouped_small_moe(
    output: torch.Tensor,
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """The experts of `x` `[M, K]` into `output` as per-expert tiles of up to
    a few thousand rows."""
    num_rows, hidden = x.shape
    num_experts, inter = w13.shape[0], w2.shape[2]
    low_row = num_rows <= LOW_ROW_PAIRS
    pad = triton.next_power_of_2(num_rows)
    if low_row:
        pad = max(16, pad)
    # Measured on Blackwell with top-1 routing over 16 experts: 32-row tiles win
    # at 160-256 rows, 16-row tiles below and at 257-456
    block_m = 32 if 160 <= num_rows <= 256 or num_rows > 456 else 16
    device = x.device
    h = torch.empty(num_rows, inter, dtype=w13.dtype, device=device)
    h_scale = torch.empty(num_rows, inter // 128, dtype=torch.float32, device=device)
    if low_row:
        # The tile kernels read the routing itself (see `_tile`)
        counts, rows = ids, weights
    else:
        rows = torch.empty(num_experts * pad, dtype=torch.int32, device=device)
        counts = torch.empty(num_experts, dtype=torch.int32, device=device)
        _route_kernel[(num_experts + triton.cdiv(num_rows, 16),)](
            ids,
            weights,
            rows,
            counts,
            output,
            output.stride(0),
            num_rows,
            E=num_experts,
            HIDDEN=hidden,
            PAD=pad,
            BLOCK=16,
            USE_PDL=_PDL,
            **_LAUNCH_PDL,
        )
    # Every expert's last tile may be partial; the last one is never occupied
    max_tiles = triton.cdiv(num_rows, block_m) + num_experts

    def grid(n_blocks: int) -> tuple[int, int]:
        return (n_blocks, max_tiles) if low_row else (max_tiles, n_blocks)

    common = dict(
        E=num_experts,
        E_PAD=triton.next_power_of_2(num_experts),
        PAD=pad,
        INTER=inter,
        BM=block_m,
        LOW_ROW=low_row,
        USE_PDL=_PDL,
        num_warps=4,
        **_LAUNCH_PDL,
    )
    _grouped_gate_up_kernel[grid(inter // 128)](
        x,
        x_scale,
        w13,
        w13_scale,
        counts,
        rows,
        num_rows,
        h,
        h_scale,
        x.stride(0),
        *x_scale.stride(),
        w13.stride(0),
        w13.stride(1),
        *w13_scale.stride(),
        K=hidden,
        NUM_STAGES=3,
        **common,
    )
    _grouped_down_kernel[grid(hidden // 128)](
        h,
        h_scale,
        w2,
        w2_scale,
        counts,
        rows,
        num_rows,
        weights,
        output,
        output.stride(0),
        w2.stride(0),
        w2.stride(1),
        *w2_scale.stride(),
        NUM_STAGES=4,
        **common,
    )
    return output


class SmallBatchExperts:
    """One layer's experts for calls of up to `MAX_ROWS` rows on Hopper, over
    the FusedMoE's DeepGEMM weights: GEMVs up to `GEMV_MAX_ROWS` rows, per-expert
    tiles above. With 16 experts of 2048 x 2048 on H100 they beat DeepGEMM up
    to ~1.5K rows."""

    GEMV_MAX_ROWS = 8
    MAX_ROWS = 1280

    def __init__(self, w13, w13_scale, w2, w2_scale):
        self.weights = (w13, w13_scale, w2, w2_scale)

    @staticmethod
    def supports(w13, w13_scale, w2, w2_scale) -> bool:
        return (
            w13.dtype == w2.dtype == torch.float8_e4m3fn
            and w13_scale.dtype == w2_scale.dtype == torch.float32
            and w13.dim() == w2.dim() == w13_scale.dim() == w2_scale.dim() == 3
            and w13.stride(-1) == w2.stride(-1) == 1
        )

    @classmethod
    def accepts(cls, x, x_scale, routing) -> bool:
        """The post-attention norm's FP8 rows with FP32 per-128 scales, and the
        router's top-1 routing (else: the stock path)."""
        return (
            0 < x.shape[0] <= cls.MAX_ROWS
            and x.dtype == torch.float8_e4m3fn
            and x_scale.dtype == torch.float32
            and routing.shape[1] == 2
        )

    def __call__(self, x, x_scale, routing):
        """BF16 `[T, hidden]` from `x` E4M3 `[T, hidden]` and `routing`, the
        router's column-major `[T, 2]` (weights, then int32 ids)."""
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        weights, ids = _precomputed_routing(x, routing, 1, False)
        moe = small_batch_moe if x.shape[0] <= self.GEMV_MAX_ROWS else grouped_small_moe
        return moe(out, x, x_scale, *self.weights, weights, ids)
