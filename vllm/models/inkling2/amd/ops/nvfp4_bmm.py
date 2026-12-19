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

from vllm.platforms.rocm import on_rdna4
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
def _e4m3_to_fp32_scaled(code):
    """`fp32` values times `2^-8` of `tl.float8e4nv` (`fp8_e4m3fn`) tensor
    `code`: placing the 7 magnitude bits (`[6:0]`) into `fp16` bits `[13:7]`
    (bias 15 vs 7) and sign bit `[7]` into `[15]` reads `2^-8` times finite
    values, subnormals included, all exactly; NaN codes (`0x7F`/`0xFF`) map
    to `fp16` quiet NaN."""
    code = code.to(tl.uint8, bitcast=True).to(tl.uint16)
    mag = code & 0x7F
    bits = (mag << 7) | ((code & 0x80) << 8)
    bits = tl.where(mag == 0x7F, bits | 0x7E00, bits).to(tl.uint16)
    return bits.to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _dequant(packed, scales, ROWS: tl.constexpr, BK: tl.constexpr):
    """`fp16` `(ROWS, BK)` values of `uint8` packed e2m1 pairs
    `(ROWS, BK // 2)` (low nibble first) with `fp8_e4m3fn` `scales`
    `(ROWS, BK // 16)`."""
    values = tl.join(_e2m1_to_fp16(packed & 0xF), _e2m1_to_fp16(packed >> 4))
    values = tl.reshape(values, (ROWS, BK))
    scales = (_e4m3_to_fp32_scaled(scales) * 256.0).to(tl.float16)
    scales = tl.broadcast_to(scales[:, :, None], (ROWS, BK // 16, 16))
    return values * tl.reshape(scales, (ROWS, BK))


@triton.jit
def _dequant_nvfp4(packed, scales, ROWS: tl.constexpr, BK: tl.constexpr):
    """`fp32` `(ROWS, BK)` values of `uint8` packed e2m1 pairs
    `(ROWS, BK // 2)` (low nibble first) with `fp8_e4m3fn` `scales`
    `(ROWS, BK // 16)`."""
    packed = packed.to(tl.uint16)
    values = tl.join(
        _e2m1_to_fp32_scaled(packed & 0xF), _e2m1_to_fp32_scaled(packed >> 4)
    )
    values = tl.reshape(values, (ROWS, BK))
    # Undo 2^-14 (e2m1) * 2^-8 (e4m3) = 2^-22 on the 16x-smaller scale tensor
    # so decoded weights and accumulators stay unscaled across full fp32 range.
    scales = _e4m3_to_fp32_scaled(scales) * 4194304.0
    scales = tl.broadcast_to(scales[:, :, None], (ROWS, BK // 16, 16))
    return values * tl.reshape(scales, (ROWS, BK))


@triton.jit
def _dequant_mxfp8(values, exponents, ROWS: tl.constexpr, BK: tl.constexpr):
    """`fp32` `(ROWS, BK)` values of `fp8_e4m3fn` `values` `(ROWS, BK)`
    times `2^(e - 127)` from `uint8` `ue8m0` `exponents` `(ROWS, BK // 32)`."""
    exponents = exponents.to(tl.uint32)
    scales = tl.where(exponents == 0, 0x00400000, exponents << 23)
    scales = scales.to(tl.float32, bitcast=True)
    scales = tl.broadcast_to(scales[:, :, None], (ROWS, BK // 32, 32))
    return (_e4m3_to_fp32_scaled(values) * 256.0) * tl.reshape(scales, (ROWS, BK))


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
    SKIP_SKINNY_MAX: tl.constexpr = 0,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_start = tile * TILE
    row_end = tl.minimum(tl.load(Tiles + max_ctas + tile), row_start + TILE)
    if SKIP_SKINNY_MAX > 0:
        # TILE > SKIP_SKINNY_MAX guarantees first_tile & (rows <= SKIP_SKINNY_MAX)
        # holds iff the expert's total routed count is <= SKIP_SKINNY_MAX.
        prev_expert = tl.load(Tiles + tile - 1, tile > 0, other=-1).to(tl.int64)
        first_tile = (tile == 0) | (prev_expert != expert)
        if first_tile & ((row_end - row_start) <= SKIP_SKINNY_MAX):
            return
    m_start = row_start + tl.program_id(1) * BM
    if m_start >= row_end:
        return
    rows = m_start + tl.arange(0, BM)
    valid = rows < row_end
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
            w = _dequant_nvfp4(w, w_scale, BN, BK).to(tl.bfloat16)
        else:
            groups = k * (BK // 32) + tl.arange(0, BK // 32)
            w = tl.load(
                Weight + w_rows[:, None] * K + kk[None, :],
                col_mask[:, None],
            )
            w_scale = tl.load(
                WeightScale + w_rows[:, None] * (K // 32) + groups[None, :],
                col_mask[:, None],
            )
            w = _dequant_mxfp8(w, w_scale, BN, BK).to(tl.bfloat16)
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
    SKINNY_MAX: tl.constexpr = 0,
):
    # For experts with at most ROWS routed rows, dequantize contiguous weight
    # and scale groups once per K block and loop only over active rows.
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_start = tile * TILE
    row_end = tl.minimum(tl.load(Tiles + max_ctas + tile), row_start + TILE)
    m_e = row_end - row_start
    if SKINNY_MAX > 0:
        prev_expert = tl.load(Tiles + tile - 1, tile > 0, other=-1).to(tl.int64)
        first_tile = (tile == 0) | (prev_expert != expert)
        if (~first_tile) | (m_e > SKINNY_MAX):
            return
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    col_mask = cols < N
    w_rows = expert * N + cols.to(tl.int64)
    lane = tl.arange(0, ROWS)
    acc = tl.zeros((ROWS, BN), tl.float32)
    for k in range(K // BK):
        kk = k * BK + tl.arange(0, BK)
        if NVFP4:
            packed = k * (BK // 2) + tl.arange(0, BK // 2)
            groups = k * (BK // 16) + tl.arange(0, BK // 16)
            w_u8 = tl.load(
                Weight + w_rows[:, None] * (K // 2) + packed[None, :],
                col_mask[:, None],
            )
            w_scale = tl.load(
                WeightScale + w_rows[:, None] * (K // 16) + groups[None, :],
                col_mask[:, None],
            )
            w = _dequant_nvfp4(w_u8, w_scale, BN, BK)
        else:
            groups = k * (BK // 32) + tl.arange(0, BK // 32)
            w_fp8 = tl.load(
                Weight + w_rows[:, None] * K + kk[None, :],
                col_mask[:, None],
            )
            w_scale = tl.load(
                WeightScale + w_rows[:, None] * (K // 32) + groups[None, :],
                col_mask[:, None],
            )
            w = _dequant_mxfp8(w_fp8, w_scale, BN, BK)
        for r in range(0, m_e):
            row = row_start + r
            src = tl.load(RowIndex + row).to(tl.int64) if GATHER else row.to(tl.int64)
            a = tl.load(Act + src * K + kk).to(tl.float32)
            partial = tl.sum(w * a[None, :], axis=1)
            acc += tl.where(lane[:, None] == r, partial[None, :], 0.0)
    if NVFP4:
        acc *= tl.load(ExpertScale + expert)
    rows = row_start + lane
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(tl.bfloat16),
        (rows < row_end)[:, None] & col_mask[None, :],
    )


# Most rows per expert handled by the GEMV path, and the largest batch size
# where a hybrid per-expert GEMV + GEMM split beats pure GEMM on RDNA4.
GEMV_MAX_ROWS = 4
HYBRID_MAX_ROWS = 64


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
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of bf16 rows `act` `[*, K]` (row
    `row_index[r]` for layout row `r`, or row `r`) by each tile's expert,
    with NVFP4 (uint8 `weight`, scaled by `expert_scale` per expert) or
    MXFP8 weights. `max_rows`, when given, must upper-bound every tile's
    active rows (a batch's tokens); experts with up to `GEMV_MAX_ROWS` rows
    take a GEMV path."""
    nvfp4 = weight.dtype == torch.uint8
    num_experts, n = weight.shape[:2]
    k = weight.shape[2] * (2 if nvfp4 else 1)
    assert act.dtype == torch.bfloat16 and act.shape[1] == k and act.is_contiguous()
    assert weight.is_contiguous() and weight_scale.is_contiguous()
    if nvfp4:
        assert expert_scale is not None
        assert weight_scale.dtype == torch.float8_e4m3fn
    else:
        assert weight.dtype == torch.float8_e4m3fn
        assert weight_scale.dtype == torch.uint8
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    tile = plan.tile
    rdna4 = on_rdna4()
    gemv = (
        (config is None or "BM" not in config)
        and max_rows is not None
        and 0 < max_rows <= min(GEMV_MAX_ROWS, tile)
    )
    hybrid = (
        rdna4
        and config is None
        and max_rows is not None
        and GEMV_MAX_ROWS < max_rows <= HYBRID_MAX_ROWS
        and tile > GEMV_MAX_ROWS
    )
    gemv_bk = 256 if k % 256 == 0 else (128 if k % 128 == 0 else 64)
    gemv_cfg = dict(BN=8, BK=gemv_bk, num_warps=1, num_stages=1)
    block_m = min(max(tile, 16), 64)
    if rdna4:
        gemm_cfg = dict(
            BM=block_m,
            BN=64,
            BK=64 if (block_m == 64 or k % 128 != 0) else 128,
            num_warps=4,
            num_stages=2 if block_m == 64 else 1,
        )
    else:
        gemm_cfg = dict(
            BM=block_m,
            BN=64,
            BK=128 if k % 128 == 0 else 64,
            num_warps=4,
            num_stages=2,
        )
    args = (act, row_index, expert_scale, weight, weight_scale, out, tiles)
    base = dict(
        max_ctas=plan.max_ctas,
        N=n,
        K=k,
        TILE=tile,
        GATHER=row_index is not None,
        NVFP4=nvfp4,
    )
    if gemv:
        gemv_cfg.update(config or {})
        assert k % gemv_cfg["BK"] == 0
        grid: tuple[int, ...] = (plan.max_ctas, triton.cdiv(n, gemv_cfg["BN"]))
        _a16_gemv_kernel[grid](
            *args,
            ROWS=triton.next_power_of_2(max_rows),
            SKINNY_MAX=0,
            **base,
            **gemv_cfg,
        )
    elif hybrid:
        assert k % gemv_cfg["BK"] == 0 and k % gemm_cfg["BK"] == 0
        _a16_gemv_kernel[(plan.max_ctas, triton.cdiv(n, gemv_cfg["BN"]))](
            *args,
            ROWS=GEMV_MAX_ROWS,
            SKINNY_MAX=GEMV_MAX_ROWS,
            **base,
            **gemv_cfg,
        )
        _a16_gemm_kernel[
            (
                plan.max_ctas,
                triton.cdiv(tile, gemm_cfg["BM"]),
                triton.cdiv(n, gemm_cfg["BN"]),
            )
        ](
            *args,
            SKIP_SKINNY_MAX=GEMV_MAX_ROWS,
            **base,
            **gemm_cfg,
        )
    else:
        gemm_cfg.update(config or {})
        assert k % gemm_cfg["BK"] == 0
        grid = (
            plan.max_ctas,
            triton.cdiv(tile, gemm_cfg["BM"]),
            triton.cdiv(n, gemm_cfg["BN"]),
        )
        _a16_gemm_kernel[grid](*args, SKIP_SKINNY_MAX=0, **base, **gemm_cfg)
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
    assert (
        act_scale.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.float8_e4m3fn
    )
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
