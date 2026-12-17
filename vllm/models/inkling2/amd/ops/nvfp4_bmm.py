# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 expert GEMMs for GPUs without NVFP4 MMA (RDNA4), and expert GEMMs
of bf16 activations (W4A16 / W8A16).

The NVFP4 values of both operands (e2m1, with an e4m3 scale per 16 values)
are decoded to fp16 and multiplied with fp32 accumulation, then each output
row is scaled by its row scale `(x_amax * w_amax) / (1536 * denominator)`,
which holds both operands' outer scales. Every decoded value `e2m1 * e4m3`
is exact in fp16, so this computes what NVIDIA's NVFP4 `tl.dot_scaled`
(`nvidia/ops/moe_sm120.py`) does, up to the order of the fp32 sums.

Activations are quantized per token by `nvfp4.nvfp4_quantize` (the gate/up
projection, whose rows gather their token's row) or by
`activation.swiglu_quantize` (the down projection); block scales are
row-major.

With bf16 activations (`bmm_a16`), the weights (NVFP4, or MXFP8 with a
ue8m0 scale per 32) are decoded to bf16, also exactly, and each row is
scaled by its expert's outer weight scale.
"""

import torch

from vllm.triton_utils import tl, triton

from .triton_bmm import ExpertPlan


@triton.jit
def _e2m1_to_fp16(code):
    """fp16 values of e2m1 codes (the low 4 bits of `code`, uint8)."""
    code = code.to(tl.uint16)
    mag = code & 7
    # 0, 0.5, then (1 + m / 2) * 2^(e - 1) for exponent e = mag >> 1 >= 1.
    bits = tl.where(
        mag >= 2,
        (((mag >> 1) + 14) << 10) | ((mag & 1) << 9),
        tl.where(mag == 1, 0x3800, 0),
    )
    bits = (bits | ((code & 8) << 12)).to(tl.uint16)
    return bits.to(tl.float16, bitcast=True)


@triton.jit
def _e2m1_to_fp32_scaled(code):
    """fp32 values times 2^-14 of e2m1 codes (the low 4 bits of uint16
    `code`): the magnitude bits placed as fp16 exponent and mantissa bits
    read 2^-14 times the value, subnormal 0.5 included, all exactly."""
    bits = ((code & 7) << 9) | ((code & 8) << 12)
    return bits.to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _dequant(packed, scales, ROWS: tl.constexpr, BK: tl.constexpr):
    """fp16 `(ROWS, BK)` values of packed e2m1 pairs `(ROWS, BK // 2)` (the
    low nibble first) with e4m3 scales `(ROWS, BK // 16)`."""
    values = tl.join(_e2m1_to_fp16(packed & 0xF), _e2m1_to_fp16(packed >> 4))
    values = tl.reshape(values, (ROWS, BK))
    scales = scales.to(tl.float32).to(tl.float16)
    scales = tl.broadcast_to(scales[:, :, None], (ROWS, BK // 16, 16))
    return values * tl.reshape(scales, (ROWS, BK))


@triton.jit
def _dequant_mxfp8(values, exponents, ROWS: tl.constexpr, BK: tl.constexpr):
    """bf16 `(ROWS, BK)` e4m3 `values` times 2^(e - 127) per 32 columns."""
    exponents = exponents.to(tl.uint32)
    scales = tl.where(exponents == 0, 0x00400000, exponents << 23)
    scales = scales.to(tl.float32, bitcast=True)
    scales = tl.broadcast_to(scales[:, :, None], (ROWS, BK // 32, 32))
    return (values.to(tl.float32) * tl.reshape(scales, (ROWS, BK))).to(tl.bfloat16)


@triton.jit(do_not_specialize=["max_ctas"])
def _a16_gemm_kernel(
    Act,
    RowIndex,
    ExpertScale,
    Weight,
    WeightScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
    NVFP4: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + max_ctas + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    src = rows.to(tl.int64)
    if GATHER:
        src = tl.load(RowIndex + rows, valid, other=0).to(tl.int64)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    col_mask = cols < N
    w_rows = expert * N + cols.to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(K // BK):
        kk = k * BK + tl.arange(0, BK)
        a = tl.load(Act + src[:, None] * K + kk[None, :], valid[:, None], other=0.0)
        if NVFP4:
            packed = k * (BK // 2) + tl.arange(0, BK // 2)
            groups = k * (BK // 16) + tl.arange(0, BK // 16)
            w = tl.load(
                Weight + w_rows[:, None] * (K // 2) + packed[None, :],
                col_mask[:, None],
            )
            w_scale = tl.load(
                WeightScale + w_rows[:, None] * (K // 16) + groups[None, :],
                col_mask[:, None],
            )
            w = _dequant(w, w_scale, BN, BK).to(tl.bfloat16)
        else:
            groups = k * (BK // 32) + tl.arange(0, BK // 32)
            w = tl.load(Weight + w_rows[:, None] * K + kk[None, :], col_mask[:, None])
            w_scale = tl.load(
                WeightScale + w_rows[:, None] * (K // 32) + groups[None, :],
                col_mask[:, None],
            )
            w = _dequant_mxfp8(w, w_scale, BN, BK)
        acc = tl.dot(a, tl.trans(w), acc)
    if NVFP4:
        acc *= tl.load(ExpertScale + expert)
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(tl.bfloat16),
        valid[:, None] & col_mask[None, :],
    )


@triton.jit(do_not_specialize=["max_ctas"])
def _a16_gemv_kernel(
    Act,
    RowIndex,
    ExpertScale,
    Weight,
    WeightScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
    NVFP4: tl.constexpr,
    PACKED: tl.constexpr,
):
    # For tiles of at most ROWS routed rows (decode), unrolled over the rows
    # with 2D math. Every product of a decoded weight and a bf16 activation
    # is exact in fp32. Nothing is reshaped: a packed byte's low/high nibble
    # multiplies the even/odd K activation, and block scales are gathered
    # per byte (or value).
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.minimum(tl.load(Tiles + max_ctas + tile), (tile + 1) * TILE)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    col_mask = cols < N
    w_rows = expert * N + cols.to(tl.int64)
    lane = tl.arange(0, ROWS)
    acc = tl.zeros((ROWS, BN), tl.float32)
    for k in range(K // BK):
        if NVFP4:
            packed = k * (BK // 2) + tl.arange(0, BK // 2)
            if PACKED:
                # Read the same logical K rows from the 16 x 128 MFMA layout.
                block = (w_rows[:, None] // 16) * (K // 128) + packed[None, :] // 64
                col = w_rows[:, None] % 16
                word = (packed[None, :] // 16) % 4
                k_lane = (packed[None, :] // 4) % 4
                w_idx = (
                    (block * 64 + k_lane * 16 + col) * 16
                    + word * 4
                    + packed[None, :] % 4
                )
                s_idx = (block * 32 + (k_lane // 2) * 16 + col) * 4 + word
            else:
                w_idx = w_rows[:, None] * (K // 2) + packed[None, :]
                s_idx = w_rows[:, None] * (K // 16) + (packed // 8)[None, :]
            w = tl.load(Weight + w_idx, col_mask[:, None]).to(tl.uint16)
            scale = tl.load(WeightScale + s_idx, col_mask[:, None]).to(tl.float32)
            lo = _e2m1_to_fp32_scaled(w & 0xF) * scale
            hi = _e2m1_to_fp32_scaled(w >> 4) * scale
        else:
            kk = k * BK + tl.arange(0, BK)
            w = tl.load(Weight + w_rows[:, None] * K + kk[None, :], col_mask[:, None])
            exponent = tl.load(
                WeightScale + w_rows[:, None] * (K // 32) + (kk // 32)[None, :],
                col_mask[:, None],
            ).to(tl.uint32)
            scale = tl.where(exponent == 0, 0x00400000, exponent << 23)
            w = w.to(tl.float32) * scale.to(tl.float32, bitcast=True)
        for r in tl.static_range(ROWS):
            row = tile * TILE + r
            valid = row < row_end
            src = row.to(tl.int64)
            if GATHER:
                src = tl.load(RowIndex + row, valid, other=0).to(tl.int64)
            if NVFP4:
                act = Act + src * K + 2 * packed
                a_lo = tl.load(act, valid, other=0.0).to(tl.float32)
                a_hi = tl.load(act + 1, valid, other=0.0).to(tl.float32)
                partial = tl.sum(lo * a_lo[None, :] + hi * a_hi[None, :], axis=1)
            else:
                a = tl.load(Act + src * K + kk, valid, other=0.0).to(tl.float32)
                partial = tl.sum(w * a[None, :], axis=1)
            acc += tl.where(lane[:, None] == r, partial[None, :], 0.0)
    if NVFP4:
        # The decoded values' 2^-14 is exact to undo with the expert scale.
        acc *= tl.load(ExpertScale + expert) * 16384.0
    rows = tile * TILE + lane
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(tl.bfloat16),
        (rows < row_end)[:, None] & col_mask[None, :],
    )


# Most rows per expert (the batch's tokens) for the GEMV path: up to here it
# beats the MMA kernel on RDNA4 (decode at low concurrency).
GEMV_MAX_ROWS = 4


def bmm_a16(
    act: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor | None,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    row_index: torch.Tensor | None = None,
    max_rows: int | None = None,
    config: dict | None = None,
    packed_nvfp4: bool = False,
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of bf16 rows `act` `[*, K]` (row
    `row_index[r]` for layout row `r`, or row `r`) by each tile's expert,
    with NVFP4 (uint8 `weight`, scaled by `expert_scale` per expert) or
    MXFP8 weights. `max_rows` bounds the rows of any one expert (a batch's
    tokens); up to `GEMV_MAX_ROWS` of them take a GEMV path."""
    nvfp4 = weight.dtype == torch.uint8
    num_experts, n = weight.shape[:2]
    k = weight.shape[2] * (2 if nvfp4 else 1)
    assert act.dtype == torch.bfloat16 and act.shape[1] == k and act.is_contiguous()
    assert weight.is_contiguous() and weight_scale.is_contiguous()
    assert not nvfp4 or expert_scale is not None
    tile = plan.tile
    gemv = max_rows is not None and max_rows <= min(2 if nvfp4 else GEMV_MAX_ROWS, tile)
    if packed_nvfp4 and not gemv:
        from . import flydsl_nvfp4

        assert expert_scale is not None
        return flydsl_nvfp4.bmm(
            act, weight, weight_scale, expert_scale, tiles, row_index, plan
        )
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    if gemv:
        rows = triton.next_power_of_2(max_rows)
        block_k = 256 if k % 256 == 0 else 128
        if nvfp4:
            cfg = dict(
                BN=8 if rows == 1 else 16, BK=block_k, num_warps=3 - min(rows, 2)
            )
        else:
            cfg = dict(BN=4 if rows <= 2 else 16, BK=block_k if rows == 1 else 128)
            cfg["num_warps"] = 2 if rows == 1 else 1
        cfg["num_stages"] = 1
    else:
        cfg = dict(BM=min(max(tile, 16), 64), BN=64, BK=128, num_warps=4, num_stages=2)
    cfg.update(config or {})
    assert k % cfg["BK"] == 0
    common = dict(
        max_ctas=plan.max_ctas,
        N=n,
        K=k,
        TILE=tile,
        BN=cfg["BN"],
        BK=cfg["BK"],
        GATHER=row_index is not None,
        NVFP4=nvfp4,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    args = (act, row_index, expert_scale, weight, weight_scale, out, tiles)
    if gemv:
        grid: tuple[int, ...] = (plan.max_ctas, triton.cdiv(n, cfg["BN"]))
        _a16_gemv_kernel[grid](*args, ROWS=rows, PACKED=packed_nvfp4, **common)
    else:
        grid = (plan.max_ctas, triton.cdiv(tile, cfg["BM"]), triton.cdiv(n, cfg["BN"]))
        _a16_gemm_kernel[grid](*args, BM=cfg["BM"], **common)
    return out


@triton.jit(do_not_specialize=["max_ctas"])
def _nvfp4_gemm_kernel(
    Act,
    ActScale,
    RowIndex,
    RowScale,
    Weight,
    WeightScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + max_ctas + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    src = rows.to(tl.int64)
    if GATHER:
        src = tl.load(RowIndex + rows, valid, other=0).to(tl.int64)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    col_mask = cols < N
    w_rows = expert * N + cols.to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(K // BK):
        packed = k * (BK // 2) + tl.arange(0, BK // 2)
        groups = k * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(Act + src[:, None] * (K // 2) + packed[None, :], valid[:, None])
        a_scale = tl.load(
            ActScale + src[:, None] * (K // 16) + groups[None, :], valid[:, None]
        )
        w = tl.load(
            Weight + w_rows[:, None] * (K // 2) + packed[None, :], col_mask[:, None]
        )
        w_scale = tl.load(
            WeightScale + w_rows[:, None] * (K // 16) + groups[None, :],
            col_mask[:, None],
        )
        acc = tl.dot(
            _dequant(a, a_scale, BM, BK),
            tl.trans(_dequant(w, w_scale, BN, BK)),
            acc,
        )
    acc *= tl.load(RowScale + rows, valid, other=0)[:, None]
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(tl.bfloat16),
        valid[:, None] & col_mask[None, :],
    )


def bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    row_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of NVFP4 rows by each tile's expert
    (`tiles`: the `moe.route` metadata), scaled by `row_scale` per layout
    row. The activation of layout row `r` is row `row_index[r]` of `act`
    (packed `[*, K // 2]`, scales `[*, K // 16]`), or row `r` without
    `row_index`. Rows past each tile's routed rows are left uninitialized."""
    num_experts, n, k_half = weight.shape
    k = 2 * k_half
    assert weight.dtype == torch.uint8 and act.dtype == torch.uint8
    assert weight_scale.shape == (num_experts, n, k // 16)
    assert act.shape[1] == k_half and act_scale.shape[1] == k // 16
    assert act.is_contiguous() and act_scale.is_contiguous()
    assert weight.is_contiguous() and weight_scale.is_contiguous()
    assert row_scale.dtype == torch.float32
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    tile = plan.tile
    block_m = min(max(tile, 16), 64)
    block_n = 64
    block_k = 128
    assert k % block_k == 0
    _nvfp4_gemm_kernel[
        (plan.max_ctas, triton.cdiv(tile, block_m), triton.cdiv(n, block_n))
    ](
        act,
        act_scale,
        row_index,
        row_scale,
        weight,
        weight_scale,
        out,
        tiles,
        max_ctas=plan.max_ctas,
        N=n,
        K=k,
        TILE=tile,
        BM=block_m,
        BN=block_n,
        BK=block_k,
        GATHER=row_index is not None,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _layout_rows_kernel(
    Src2Dst,
    Amax,
    Tiles,
    WAmax,
    WDenominator,
    RowIndex,
    RowScale,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slots = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.num_programs(0) * BLOCK
    dst = tl.load(Src2Dst + slots, slots < n, other=-1)
    local = dst >= 0
    token = slots // TOPK
    tl.store(RowIndex + dst, token.to(tl.int32), local)
    if Amax is not None:
        expert = tl.load(Tiles + dst // TILE, local, other=0)
        amax = tl.load(Amax + token, local, other=0.0)
        w_amax = tl.load(WAmax + expert, local, other=0.0)
        # As the NVIDIA route: (x_amax * w_amax) * rcp_rn(1536 * denominator).
        rcp = tl.div_rn(1.0, 1536.0 * tl.load(WDenominator))
        tl.store(RowScale + dst, (amax * w_amax) * rcp, local)


def layout_rows(
    src2dst: torch.Tensor,
    amax: torch.Tensor | None,
    tiles: torch.Tensor,
    weight_amax: torch.Tensor | None,
    weight_denominator: torch.Tensor | None,
    topk: int,
    plan: ExpertPlan,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The token (`bmm`'s `row_index`) of each local layout row and, from
    each token's NVFP4 activation `amax`, its gate/up output scale."""
    n = src2dst.numel()
    row_index = torch.empty(plan.rows, dtype=torch.int32, device=src2dst.device)
    row_scale = None
    if amax is not None:
        row_scale = torch.empty(plan.rows, dtype=torch.float32, device=src2dst.device)
    if n:
        block = 256 if n % 256 == 0 else topk
        _layout_rows_kernel[(n // block,)](
            src2dst,
            amax,
            tiles,
            weight_amax,
            weight_denominator,
            row_index,
            row_scale,
            TOPK=topk,
            TILE=plan.tile,
            BLOCK=block,
        )
    return row_index, row_scale
