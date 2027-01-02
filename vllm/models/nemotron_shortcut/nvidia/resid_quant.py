# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Nemotron Shortcut residual / norm / quant folds.

Around the fused wide-residual kernels of `resid_fast.py`, the step still runs
separate passes that only re-read what a producer just wrote. Each fold below
moves one of them into its producer and is bit-identical to the separate pass
(same values, same bytes):

* NVFP4 reads: the boundary kernel emits the read that feeds an NVFP4 GEMM (GDP
  in_proj, dense-MLP up_proj, shared-expert up_proj) NVFP4-quantized, exactly as
  vLLM's `cvt_fp16_to_fp4` quantizes its bf16 value (16-column bf16 abs max,
  `rcp.approx.ftz` scale math, E4M3 / E2M1 `cvt.rn.satfinite`, 128x4-swizzled
  scale factors, zero scale factors on the padding rows of the last 128-row tile);
* FP8 routed read: it also emits the routed read as static FP8 for the MoE's
  latent fc1, as the compiled `QuantFP8` kernel quantizes its bf16 value;
* MoE add: the MoE's shared + routed add (a bf16 add) happens inside the
  MoE-end boundary kernel (fp32 sum rounded to bf16, as torch's add);
* gated norm + quant: the GDP output gate's grouped RMSNorm (the Inductor kernel
  transcribed statement by statement, same tile and reduction tree) and
  out_proj's NVFP4 quant in one kernel;
* relu2 + quant: the soft-clamped relu2 (Inductor's expression) and down_proj's
  NVFP4 quant in one kernel (dense MLP and shared experts);
* GDP output: the GDP core output is allocated empty; the GDP op zeroes the
  rows it leaves unwritten (padding rows, profile runs), so every row holds what
  the zero fill gave it;
* latent fc2 norm + quant: the MoE's routed output transform (RMSNorm, then the
  latent fc2's static FP8 input quant and GEMM) runs the norm and the quant as
  one kernel, vLLM's `rms_norm_static_fp8_quant`: the C rms_norm kernel's
  arithmetic, its value rounded through bf16, then `x * (1 / s)`, clamp +-448,
  E4M3 (RN, satfinite): the bytes the rms_norm + QuantFP8 kernels write. Eager /
  opaque-op calls only (never in a traced graph).

The kernels compute each output byte as the replaced kernels do (same
statements per element, same reduction trees); only the work per thread, the
NVFP4 packing and the store width differ: the gated norm loads and multiplies
each element once and handles up to two (row, head) slots per thread, both quant
kernels convert E2M1 pairs in one instruction and store 32-bit words, and the
boundary kernel is capped at 128 registers where it holds two residual writes
(the MoE end), which fits two CTAs per SM.

Each fold applies per layer where its consumer qualifies (`prepare`); the
model falls back to the separate passes everywhere else.

Credits: Shaun Kotek wrote the fused clamped relu2 / gated RMSNorm + NVFP4
quant; the NVFP4 reads, the MoE add and the GDP output fold come from Daniel
Afrimi's disaggregated-serving work; the residual kernel this extends is Amit
Zuker's.
"""

import os
from typing import Any, NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation as _QuantizedActivation,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    get_input_quant_key as _get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic as _kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from . import resid_fast as _rf

logger = init_logger(__name__)


# The boundary kernel's register cap where it holds two residual writes (the
# MoE end, without PDL): two CTAs per SM instead of one.
RESID_MAXNREG = 128

# Read output modes of the boundary kernel (read B keeps resid_fast's B_* modes
# and adds B_NVFP4).
A_BF16, A_NVFP4, A_BF16_FP8 = 0, 1, 2
B_NVFP4 = 3

# ----------------------------------------------------------------------------- quant helpers
# vLLM's NVFP4 activation quant (csrc/quantization/fp4/nvfp4_utils.cuh,
# cvt_warp_fp16_to_fp4 with 16 elements per thread) per 16 columns of a bf16 row:
#   vecMax  = max |x|                                      (exact on bf16 values)
#   SF      = gs * (vecMax * rcp.approx.ftz(6))  -> E4M3 (cvt.rn.satfinite), byte stored
#   scale   = SF != 0 ? rcp.approx.ftz(float(SF) * rcp.approx.ftz(gs)) : 0
#   q       = E2M1(x * scale) per pair (cvt.rn.satfinite.e2m1x2.f32: odd element high nibble)
# Scale factors in the 128x4 swizzled layout [numMTiles, numKTiles, 32, 4, 4].


if os.environ.get("TRITON_INTERPRET", "0") == "1":  # pragma: no cover - no inline asm

    @triton.jit
    def _rcp_approx(x):
        return 1.0 / x

    @triton.jit
    def _e4m3_byte(x):
        return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)

    @triton.jit
    def _e2m1_nibble(x):
        return (x * 0).to(tl.int32)

else:

    @triton.jit
    def _rcp_approx(x):
        return tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _e4m3_byte(x):
        # fp32 -> E4M3 (cvt.rn.satfinite, as __nv_fp8_e4m3(float)), as an int32 byte.
        bits = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $1, $1; cvt.u32.u16 $0, t; }",
            "=r,f",
            [x],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        return bits & 0xFF

    @triton.jit
    def _e2m1_nibble(x):
        # fp32 -> its E2M1 code (cvt.rn.satfinite.e2m1x2.f32 converts each lane of
        # the pair on its own; the other lane here is +0, code 0).
        return tl.inline_asm_elementwise(
            "{ .reg .b8 t; .reg .f32 z; mov.f32 z, 0f00000000; "
            "cvt.rn.satfinite.e2m1x2.f32 t, z, $1; cvt.u32.u8 $0, t; }",
            "=r,f",
            [x],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )


if os.environ.get("TRITON_INTERPRET", "0") == "1":  # pragma: no cover

    @triton.jit
    def _st_u8(ptr, val, m):
        tl.store(ptr, val.to(tl.uint8), m)

else:

    @triton.jit
    def _st_u8(ptr, val, m):
        # One byte per lane, in the layout the value already has (lanes holding
        # the same element store the same byte): no layout conversion.
        return tl.inline_asm_elementwise(
            "{ .reg .pred p; .reg .b16 h; setp.ne.b32 p, $2, 0; cvt.u16.u32 h, $3; "
            "@p st.global.b8 [$1], h; }",
            "=r,l,r,r",
            [ptr, m.to(tl.int32), val],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _sf_offsets(row, k, KT: tl.constexpr):
    # cvt_quant_to_fp4_get_sf_out_offset: (mTile * numKTiles + kTile) * 512
    #   + (row % 32) * 16 + ((row / 32) % 4) * 4 + (k % 4)
    return (
        ((row >> 7) * KT + (k >> 2)) * 512
        + (row & 31) * 16
        + ((row >> 5) & 3) * 4
        + (k & 3)
    )


@triton.jit
def _q4_groups(y, gs, rcp6, rgs):
    """NVFP4 of y [G, 16] (fp32 values of bf16 numbers): (E4M3 SF bytes [G],
    E2M1 bytes [G, 8], both int32; byte b of a group = codes 2b | 2b+1 << 4).
    The pairs are combined by an exact integer sum over the pair axis (a lane
    reduction), so no layout conversion moves the values through shared memory."""
    G: tl.constexpr = y.shape[0]
    amax = tl.max(tl.abs(y), axis=1)
    sf8 = _e4m3_byte(gs * (amax * rcp6))
    sfv = sf8.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    osc = tl.where(sfv != 0.0, _rcp_approx(sfv * rgs), 0.0)
    nib = _e2m1_nibble(y * osc[:, None]) & 0xF
    sh = (tl.arange(0, 2) * 4)[None, None, :]
    byte = tl.sum(tl.reshape(nib, [G, 8, 2]) << sh, axis=2)
    return sf8, byte


@triton.jit
def _q4_row_chunk(
    o,
    c: tl.constexpr,
    row,
    Q,
    SF,
    gs,
    rcp6,
    rgs,
    H: tl.constexpr,
    R: tl.constexpr,
    KT: tl.constexpr,
    PACKED: tl.constexpr = False,
):
    """Quantize columns [c R, (c + 1) R) of row `row` (o: fp32 [1, R] or [R],
    lanes past H hold 0) as cvt_fp16_to_fp4 quantizes their bf16 value."""
    G: tl.constexpr = R // 16
    y = tl.reshape(o.to(tl.bfloat16).to(tl.float32), [G, 16])
    g = c * G + tl.arange(0, G)
    if PACKED:
        sf8, word = _q4_groups_pk(y, gs, rcp6, rgs)
        col = g[:, None] * 8 + (tl.arange(0, 2) * 4)[None, :]
        _st_u32(Q + row * (H // 2) + col, word, col < H // 2)
    else:
        sf8, byte = _q4_groups(y, gs, rcp6, rgs)
        col = g[:, None] * 8 + tl.arange(0, 8)[None, :]
        _st_u8(Q + row * (H // 2) + col, byte, col < H // 2)
    _st_u8(SF + _sf_offsets(row, g, KT), sf8, g < H // 16)


@triton.jit
def _zero_sf_row(SF, row, KT: tl.constexpr, NKP2: tl.constexpr):
    # A padding row of the last 128-row tile: zero scale factors, as the quant
    # kernel writes them.
    k = tl.arange(0, NKP2)
    tl.store(SF + _sf_offsets(row, k, KT), tl.zeros([NKP2], tl.uint8), k < KT * 4)


@triton.jit
def _q_params(GS):
    gs = tl.load(GS)
    rcp6 = _rcp_approx(tl.full([1], 6.0, tl.float32))
    rgs = _rcp_approx(gs)
    return gs, rcp6, rgs


if os.environ.get("TRITON_INTERPRET", "0") == "1":  # pragma: no cover - no inline asm

    @triton.jit
    def _e2m1x2_byte(even, odd):
        return (even * 0).to(tl.int32)

    @triton.jit
    def _st_u32(ptr, val, m):
        tl.store(ptr.to(tl.pointer_type(tl.int32)), val, m)

else:

    @triton.jit
    def _e2m1x2_byte(even, odd):
        # The byte of a pair: cvt.rn.satfinite.e2m1x2.f32 d, odd, even (odd high
        # nibble), as cvt_fp16_to_fp4 converts it; the same codes _e2m1_nibble
        # gives each element on its own.
        return tl.inline_asm_elementwise(
            "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; cvt.u32.u8 $0, t; }",
            "=r,f,f",
            [even, odd],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _st_u32(ptr, val, m):
        # One 32-bit word per lane, in the layout the value already has.
        return tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.b32 [$1], $3; }",
            "=r,l,r,r",
            [ptr, m.to(tl.int32), val],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _q4_groups_pk(y, gs, rcp6, rgs):
    """_q4_groups with the data bytes packed: (E4M3 SF bytes [G], words [G, 2]
    int32: word h holds the bytes of elements 8h .. 8h + 7 of the group, byte b
    at bits 8b). Same scale math and the same element products as _q4_groups; a
    pair's two codes come from one cvt instead of two."""
    G: tl.constexpr = y.shape[0]
    amax = tl.max(tl.abs(y), axis=1)
    sf8 = _e4m3_byte(gs * (amax * rcp6))
    sfv = sf8.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    osc = tl.where(sfv != 0.0, _rcp_approx(sfv * rgs), 0.0)
    v = tl.reshape(y * osc[:, None], [G, 2, 4, 2])
    even, odd = tl.split(v)
    byte = _e2m1x2_byte(even, odd)  # [G, 2, 4]
    sh = (tl.arange(0, 4) * 8)[None, None, :]
    word = tl.sum(byte << sh, axis=2)  # disjoint fields: the sum is the OR
    return sf8, word


# ----------------------------------------------------------------------------- resid kernel
@triton.jit
def _row_ptrs_q(
    X,
    U1,
    U2,
    U2B,
    x0,
    r0_base,
    H: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    NCH: tl.constexpr,
):
    """resid_fast._row_ptrs plus the second part of a split U2 (the MoE add)."""
    S: tl.constexpr = 3 * H
    ptr_t = ()
    for c in tl.static_range(NCH):
        r0_index = c * R0_BLOCK + r0_base
        px = X + (r0_index + S * x0)
        pu = r0_index + H * x0
        ptr_t = ptr_t + (  # type: ignore[assignment]
            (px, px + H, px + 2 * H, U1 + pu, U2 + pu, U2B + pu, r0_index < H),
        )
    return ptr_t


@triton.jit
def _prefetch_row_q(
    ptr_t,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    U2_SPLIT: tl.constexpr,
    NCH: tl.constexpr,
):
    for c in tl.static_range(NCH):
        p0, p1, p2, pu1, pu2, pu2b, m = ptr_t[c]
        mi = m.to(tl.int32)
        _rf._prefetch_l1(p0, mi)
        _rf._prefetch_l1(p1, mi)
        _rf._prefetch_l1(p2, mi)
        if HAS_U1:
            _rf._prefetch_l1(pu1, mi)
        if HAS_U2:
            _rf._prefetch_l1(pu2, mi)
            if U2_SPLIT:
                _rf._prefetch_l1(pu2b, mi)


@triton.jit
def _resid_q_row(
    X,
    U1,
    U2,
    U2B,
    OUT,
    RET1,
    GAIN1,
    RET2,
    GAIN2,
    LA,
    NA,
    OA,
    OA8,
    QA,
    SFA,
    QSA,
    LB,
    NB,
    OB,
    OB1,
    OB2,
    SB0,
    SB1,
    SB2,
    QB,
    SFB,
    QSB,
    H: tl.constexpr,
    HF: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    FORGET: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    U2_SPLIT: tl.constexpr,
    STORE: tl.constexpr,
    NREAD: tl.constexpr,
    A_MODE: tl.constexpr,
    B_MODE: tl.constexpr,
    B_PAT: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
    PACKED: tl.constexpr,
    KT: tl.constexpr,
):
    """resid_fast._nemotron_shortcut_resid_smallt_kernel's row, statement for statement, with
    the extra output modes (A_NVFP4 / A_BF16_FP8 / B_NVFP4) and a split U2.
    Every value the original computes is computed the same way; the new outputs
    only read the finished read values."""
    S: tl.constexpr = 3 * H
    NCH: tl.constexpr = (H + R0_BLOCK - 1) // R0_BLOCK
    row = tl.program_id(0)
    xoffset = row * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    x0 = xindex
    tl.static_assert(XBLOCK == 1)
    ptr_t = _row_ptrs_q(X, U1, U2, U2B, x0, r0_base, H, R0_BLOCK, NCH)
    if not USE_PDL and not PACKED:
        _prefetch_row_q(ptr_t, HAS_U1, HAS_U2, U2_SPLIT, NCH)

    zero = tl.full([1, 1], 0.0, tl.float32)
    r1_0 = zero
    r1_1 = zero
    r1_2 = zero
    g1_0 = zero
    g1_1 = zero
    g1_2 = zero
    r2_0 = zero
    r2_1 = zero
    r2_2 = zero
    g2_0 = zero
    g2_1 = zero
    g2_2 = zero
    if HAS_U1:
        r1_0 = _rf._retention_x(RET1, 0, FORGET)
        r1_1 = _rf._retention_x(RET1, 1, FORGET)
        r1_2 = _rf._retention_x(RET1, 2, FORGET)
        g1_0 = _rf._write_gain(GAIN1, 0)
        g1_1 = _rf._write_gain(GAIN1, 1)
        g1_2 = _rf._write_gain(GAIN1, 2)
    if HAS_U2:
        r2_0 = _rf._retention_x(RET2, 0, FORGET)
        r2_1 = _rf._retention_x(RET2, 1, FORGET)
        r2_2 = _rf._retention_x(RET2, 2, FORGET)
        g2_0 = _rf._write_gain(GAIN2, 0)
        g2_1 = _rf._write_gain(GAIN2, 1)
        g2_2 = _rf._write_gain(GAIN2, 2)
    fa0 = zero
    fa1 = zero
    fa2 = zero
    fb0 = zero
    fb1 = zero
    fb2 = zero
    if NREAD >= 1:
        fa0 = _rf._read_gain(LA, 0)
        fa1 = _rf._read_gain(LA, 1)
        fa2 = _rf._read_gain(LA, 2)
    if NREAD >= 2:
        fb0 = _rf._read_gain(LB, 0)
        fb1 = _rf._read_gain(LB, 1)
        fb2 = _rf._read_gain(LB, 2)
    sc0 = zero
    sc1 = zero
    sc2 = zero
    if NREAD >= 2:  # noqa: SIM102 (constexpr branches in a Triton kernel)
        if B_MODE == 1:
            sc0 = tl.broadcast_to(tl.load(SB0 + 0), [1, 1])
            sc1 = tl.broadcast_to(tl.load(SB1 + 0), [1, 1])
            sc2 = tl.broadcast_to(tl.load(SB2 + 0), [1, 1])
    # Quant parameters (consumer scales: no kernel writes them). Bound only in
    # the constexpr branches that use them.
    if A_MODE == 2:
        sa8 = tl.broadcast_to(tl.load(QSA + 0), [1, 1])
    if A_MODE == 1:
        gsa, rcp6a, rgsa = _q_params(QSA)
    if B_MODE == 3:
        gsb, rcp6b, rgsb = _q_params(QSB)
    wa_t = ()
    wb_t = ()
    for c in tl.static_range(NCH):
        r0_index = c * R0_BLOCK + r0_base
        r0_mask = r0_index < H
        if NREAD >= 1:
            wa_t = wa_t + (tl.load(NA + r0_index, r0_mask, other=0.0),)  # type: ignore[assignment]
        if NREAD >= 2:
            wb_t = wb_t + (tl.load(NB + r0_index, r0_mask, other=0.0),)  # type: ignore[assignment]

    if USE_PDL:
        _rf._gdc_wait()
        if not PACKED:
            _prefetch_row_q(ptr_t, HAS_U1, HAS_U2, U2_SPLIT, NCH)

    ld_t = ()
    for c in tl.static_range(NCH):
        p0, p1, p2, pu1, pu2, pu2b, m = ptr_t[c]
        a0 = tl.load(p0, m, other=0.0)
        a1 = tl.load(p1, m, other=0.0)
        a2 = tl.load(p2, m, other=0.0)
        u1 = a0
        u2 = a0
        u2b = a0
        if HAS_U1:
            u1 = tl.load(pu1, m, other=0.0)
        if HAS_U2:
            u2 = tl.load(pu2, m, other=0.0)
            if U2_SPLIT:
                u2b = tl.load(pu2b, m, other=0.0)
        ld_t = ld_t + ((a0, a1, a2, u1, u2, u2b),)  # type: ignore[assignment]

    acc_a = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    acc_b = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    pend_b = acc_b
    odd = (r0_base % 2) == 1
    sa_t = ()
    sb_t = ()
    for c in tl.static_range(NCH):
        r0_index = c * R0_BLOCK + r0_base
        m = r0_index < H
        a0, a1, a2, u1, u2, u2b = ld_t[c]
        if HAS_U1:
            u1 = u1.to(tl.float32)
            a0 = _rf._write_x(a0, u1, r1_0, g1_0)
            a1 = _rf._write_x(a1, u1, r1_1, g1_1)
            a2 = _rf._write_x(a2, u1, r1_2, g1_2)
        if HAS_U2:
            u2 = u2.to(tl.float32)
            if U2_SPLIT:
                # MoE add: the MoE output is the bf16 sum of its two parts, as
                # torch's bf16 add computes it (fp32 add, one rounding).
                u2 = (u2 + u2b.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            a0 = _rf._write_x(a0, u2, r2_0, g2_0)
            a1 = _rf._write_x(a1, u2, r2_1, g2_1)
            a2 = _rf._write_x(a2, u2, r2_2, g2_2)
        if STORE:
            tl.store(OUT + (r0_index + S * x0), a0, m)
            tl.store(OUT + (H + r0_index + S * x0), a1, m)
            tl.store(OUT + (2 * H + r0_index + S * x0), a2, m)
        if NREAD >= 1:
            sa = _rf._mix_x(a0, a1, a2, fa0, fa1, fa2)
            acc_a = tl.where(m, tl.fma(sa, sa, acc_a), acc_a)
            sa_t = sa_t + (sa,)  # type: ignore[assignment]
        if NREAD >= 2:
            sb = _rf._mix_x(a0, a1, a2, fb0, fb1, fb2)
            acc_b, pend_b = _rf._sumsq_static(sb, acc_b, pend_b, m, c, odd, B_PAT)
            sb_t = sb_t + (sb,)  # type: ignore[assignment]

    if NREAD >= 1:
        rstd_a = _rf._rstd(acc_a, HF, EPS_A)
        rstd_b = rstd_a
        if NREAD >= 2:
            rstd_b = _rf._rstd(acc_b, HF, EPS_B)
        if USE_PDL:
            _rf._gdc_launch_dependents_after(rstd_b)
        for c in tl.static_range(NCH):
            r0_index = c * R0_BLOCK + r0_base
            m = r0_index < H
            wa = wa_t[c].to(tl.float32)  # type: ignore[var-annotated]
            na = sa_t[c] * rstd_a
            na = na.to(tl.float32)
            oa = na * wa
            if A_MODE == 1:
                _q4_row_chunk(
                    oa, c, row, QA, SFA, gsa, rcp6a, rgsa, H, R0_BLOCK, KT, PACKED
                )
            else:
                tl.store(OA + (r0_index + H * x0), oa, m)
                if A_MODE == 2:
                    ya = oa.to(tl.bfloat16).to(tl.float32)
                    tl.store(OA8 + (r0_index + H * x0), _rf._fp8_static_v(ya, sa8), m)
            if NREAD >= 2:
                wb = wb_t[c].to(tl.float32)
                nb = sb_t[c] * rstd_b
                nb = nb.to(tl.float32)
                ob = nb * wb
                if B_MODE == 1:
                    ob = ob.to(tl.float32)
                    tl.store(OB + (r0_index + H * x0), _rf._fp8_static_v(ob, sc0), m)
                    tl.store(OB1 + (r0_index + H * x0), _rf._fp8_static_v(ob, sc1), m)
                    tl.store(OB2 + (r0_index + H * x0), _rf._fp8_static_v(ob, sc2), m)
                elif B_MODE == 3:
                    _q4_row_chunk(
                        ob, c, row, QB, SFB, gsb, rcp6b, rgsb, H, R0_BLOCK, KT
                    )
                else:
                    tl.store(OB + (r0_index + H * x0), ob, m)


@triton.jit(do_not_specialize=["T"])
def _nemotron_shortcut_resid_q_kernel(
    X,
    U1,
    U2,
    U2B,
    OUT,
    RET1,
    GAIN1,
    RET2,
    GAIN2,
    LA,
    NA,
    OA,
    OA8,
    QA,
    SFA,
    QSA,
    LB,
    NB,
    OB,
    OB1,
    OB2,
    SB0,
    SB1,
    SB2,
    QB,
    SFB,
    QSB,
    T,
    H: tl.constexpr,
    HF: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    FORGET: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    U2_SPLIT: tl.constexpr,
    STORE: tl.constexpr,
    NREAD: tl.constexpr,
    A_MODE: tl.constexpr,
    B_MODE: tl.constexpr,
    B_PAT: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
    PACKED: tl.constexpr,
    KT: tl.constexpr,
    NKP2: tl.constexpr,
):
    # Programs [0, T): one row each (resid_fast's small-T kernel). Programs
    # [T, roundup(T, 128)) exist only with an NVFP4 output and zero the scale
    # factors of those padding rows.
    row = tl.program_id(0)
    if row < T:
        _resid_q_row(
            X, U1, U2, U2B, OUT, RET1, GAIN1, RET2, GAIN2,
            LA, NA, OA, OA8, QA, SFA, QSA,
            LB, NB, OB, OB1, OB2, SB0, SB1, SB2, QB, SFB, QSB,
            H, HF, EPS_A, EPS_B, FORGET, HAS_U1, HAS_U2, U2_SPLIT, STORE, NREAD,
            A_MODE, B_MODE, B_PAT, XBLOCK, R0_BLOCK, USE_PDL, PACKED, KT,
        )  # fmt: skip
    else:
        if USE_PDL:
            # The output buffers may be memory the previous kernel still reads.
            _rf._gdc_wait()
        if A_MODE == 1:
            _zero_sf_row(SFA, row, KT, NKP2)
        if B_MODE == 3:
            _zero_sf_row(SFB, row, KT, NKP2)


def _round128(t):
    return (t + 127) // 128 * 128


def resid_fused_q(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    u2b: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    qa_scale: torch.Tensor | None,
    qb_scale: torch.Tensor | None,
    store: bool,
    nread: int,
    a_mode: int,
    b_mode: int,
    eps_a: float,
    eps_b: float,
    forget: float,
    r0_block: int,
    b_pat: int,
) -> tuple[torch.Tensor, ...]:
    """resid_fast.resid_fused with the folds' outputs. Returns
    `(streams_or_token, out_a, out_a8, qa, sfa, out_b, out_b1, out_b2, qb, sfb)`
    (0-element tensors where unused): out_a bf16 (A_BF16, A_BF16_FP8), out_a8
    static FP8 of out_a (A_BF16_FP8), qa / sfa NVFP4 data [T, H/2] and swizzled
    scale factors [roundup(T, 128), H/16] (A_NVFP4); read B as resid_fast, or
    qb / sfb (B_NVFP4). `u2b`: the second part of a split U2 (the MoE add)."""
    assert x.dtype == torch.float32 and x.dim() == 2
    T, S = x.shape
    H = S // 3
    _rf.check_hidden_size(H)
    dev = x.device
    x = _rf._aligned(x)
    outs = _q_outputs(x, T, H, store, nread, a_mode, b_mode)
    if T == 0:
        return outs
    out, out_a, out_a8, qa, sfa, out_b, out_b1, out_b2, qb, sfb = outs
    assert u2 is None or u1 is not None
    assert u2b is None or u2 is not None
    assert T <= _rf.SMALLT_MAX, T
    nvfp4 = a_mode == A_NVFP4 or (nread >= 2 and b_mode == B_NVFP4)
    if nvfp4:
        assert H % 64 == 0, H
    # On SM107 a single NVFP4 read can pack eight values per write and
    # skip the per-element L1 prefetch hints. Large single-update stores
    # benefit from retaining the original prefetch and store schedule.
    max_packed_rows = 8192 if not store or u2b is not None else 2048
    packed = (
        H == 5632
        and r0_block == _rf.R0_DEFAULT
        and nread == 1
        and a_mode == A_NVFP4
        and u1 is not None
        and (u2 is None or u2b is not None)
        and max_packed_rows >= T
        and current_platform.is_device_capability(107, device_id=x.get_device())
    )
    pdl = T <= _rf.SMALLT_PDL_MAX
    extra: dict[str, bool | int] = {"launch_pdl": True} if pdl else {}
    if u2 is not None and not pdl:
        # Same TTGIR, ptxas allocation capped: 2 CTAs per SM.
        extra["maxnreg"] = RESID_MAXNREG

    def p(t):
        return _rf._aligned(t) if t is not None and t.numel() > 0 else x

    def o(t):
        return t if t.numel() > 0 else x

    grid = _round128(T) if nvfp4 else T
    kt = (H + 63) // 64
    _nemotron_shortcut_resid_q_kernel[(grid,)](
        x, p(u1), p(u2), p(u2b), out if store else x,
        p(ret1), p(gain1), p(ret2), p(gain2),
        p(la), p(na), o(out_a), o(out_a8), o(qa), o(sfa), p(qa_scale),
        p(lb), p(nb), o(out_b), o(out_b1), o(out_b2), p(sb0), p(sb1), p(sb2),
        o(qb), o(sfb), p(qb_scale),
        T,
        H=H, HF=float(H), EPS_A=float(eps_a), EPS_B=float(eps_b), FORGET=float(forget),
        HAS_U1=u1 is not None, HAS_U2=u2 is not None, U2_SPLIT=u2b is not None,
        STORE=bool(store), NREAD=int(nread), A_MODE=int(a_mode), B_MODE=int(b_mode),
        B_PAT=int(b_pat), XBLOCK=1, R0_BLOCK=int(r0_block), USE_PDL=pdl, PACKED=packed,
        KT=kt, NKP2=triton.next_power_of_2(kt * 4),
        num_warps=8, num_stages=1, **extra,
    )  # fmt: skip
    del dev
    return outs


def _q_outputs(x, T, H, store, nread, a_mode, b_mode):
    """The op's output tensors (shared by the real and the fake impl)."""
    f32 = x.new_empty(0)
    bf16 = x.new_empty(0, dtype=torch.bfloat16)
    fp8 = torch.float8_e4m3fn
    u8 = torch.uint8
    out = x.new_empty((T, 3 * H)) if store else f32
    out_a, out_a8 = bf16, x.new_empty(0, dtype=fp8)
    qa, sfa = x.new_empty(0, dtype=u8), x.new_empty(0, dtype=u8)
    if nread >= 1:
        if a_mode == A_NVFP4:
            qa = x.new_empty((T, H // 2), dtype=u8)
            sfa = x.new_empty((_round128(T), H // 16), dtype=u8)
        else:
            out_a = x.new_empty((T, H), dtype=torch.bfloat16)
            if a_mode == A_BF16_FP8:
                out_a8 = x.new_empty((T, H), dtype=fp8)
    out_b = x.new_empty(0, dtype=torch.bfloat16)
    out_b1, out_b2 = x.new_empty(0, dtype=fp8), x.new_empty(0, dtype=fp8)
    qb, sfb = x.new_empty(0, dtype=u8), x.new_empty(0, dtype=u8)
    if nread >= 2:
        if b_mode == B_NVFP4:
            qb = x.new_empty((T, H // 2), dtype=u8)
            sfb = x.new_empty((_round128(T), H // 16), dtype=u8)
        elif b_mode == _rf.B_FP8X3:
            out_b = x.new_empty((T, H), dtype=fp8)
            out_b1 = x.new_empty((T, H), dtype=fp8)
            out_b2 = x.new_empty((T, H), dtype=fp8)
        else:
            dt = torch.bfloat16 if b_mode == _rf.B_BF16 else torch.float32
            out_b = x.new_empty((T, H), dtype=dt)
    return out, out_a, out_a8, qa, sfa, out_b, out_b1, out_b2, qb, sfb


def _resid_q_op(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    u2b: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    qa_scale: torch.Tensor | None,
    qb_scale: torch.Tensor | None,
    store: bool,
    nread: int,
    a_mode: int,
    b_mode: int,
    eps_a: float,
    eps_b: float,
    forget: float,
    r0_block: int,
    b_pat: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return resid_fused_q(
        x, u1, ret1, gain1, u2, u2b, ret2, gain2, la, na, lb, nb, sb0, sb1, sb2,
        qa_scale, qb_scale, store, nread, a_mode, b_mode, eps_a, eps_b, forget,
        r0_block, b_pat,
    )  # fmt: skip


def _resid_q_fake(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    u2b: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    qa_scale: torch.Tensor | None,
    qb_scale: torch.Tensor | None,
    store: bool,
    nread: int,
    a_mode: int,
    b_mode: int,
    eps_a: float,
    eps_b: float,
    forget: float,
    r0_block: int,
    b_pat: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    T, S = x.shape
    return _q_outputs(x, T, S // 3, store, nread, a_mode, b_mode)


# ----------------------------------------------------------------------------- relu2 + quant
@triton.jit(do_not_specialize=["T"])
def _relu2_q2_kernel(
    X,
    GS,
    Q,
    SF,
    T,
    x_stride,
    H: tl.constexpr,
    BLOCK_G: tl.constexpr,
    KT: tl.constexpr,
    NKP2: tl.constexpr,
):
    """Inductor's clamped relu2 of NemotronShortcutClampedActivation (clamp 16:
    x * 0.0625, libdevice tanh, * 16, NaN-propagating max with 0, square; fp32
    throughout, bf16 at the store), then cvt_fp16_to_fp4 of that bf16 value.
    Programs [0, n_main) quantize BLOCK_G 16-column groups of the flattened
    (row, group) space each; the rest zero the padding rows' scale factors. The
    NVFP4 bytes come from _q4_groups_pk and are stored as 32-bit words in the
    value's layout, the SF bytes with _st_u8 (no layout conversion)."""
    GPR: tl.constexpr = H // 16  # groups per row
    pid = tl.program_id(0)
    n_main = (T * GPR + BLOCK_G - 1) // BLOCK_G
    if pid < n_main:
        gs, rcp6, rgs = _q_params(GS)
        gi = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        mg = gi < T * GPR
        row = gi // GPR
        kg = gi % GPR
        j = tl.arange(0, 16)[None, :]
        tmp0 = tl.load(
            X + row.to(tl.int64)[:, None] * x_stride + kg[:, None] * 16 + j,
            mg[:, None],
            other=0.0,
        )
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.full([1, 1], 0.0625, tl.float32)
        tmp3 = tmp1 * tmp2
        tmp4 = libdevice.tanh(tmp3)
        tmp5 = tl.full([1, 1], 16.0, tl.float32)
        tmp6 = tmp4 * tmp5
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 0, tl.int32)
        tmp9 = tl.maximum(tmp8, tmp7, tl.PropagateNan.ALL)
        tmp10 = tmp9 * tmp9
        sf8, word = _q4_groups_pk(tmp10.to(tl.bfloat16).to(tl.float32), gs, rcp6, rgs)
        col = kg[:, None] * 8 + (tl.arange(0, 2) * 4)[None, :]
        _st_u32(Q + row[:, None] * (H // 2) + col, word, mg[:, None] & (col >= 0))
        _st_u8(SF + _sf_offsets(row, kg, KT), sf8, mg)
    else:
        _zero_sf_row(SF, T + (pid - n_main), KT, NKP2)


RELU2_Q2_BLOCK_G = 256
RELU2_Q2_WARPS = 4
RELU2_SHORT_MAX_ELEMENTS = 2**20
RELU2_SHORT_BLOCK_G = {(10, 0): 32, (10, 3): 64}


def relu2_quant(x: torch.Tensor, gs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, H = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1 and H % 64 == 0
    q = x.new_empty((T, H // 2), dtype=torch.uint8)
    sf = x.new_empty((_round128(T), H // 16), dtype=torch.uint8)
    if T == 0:
        return q, sf
    kt = H // 64
    # Smaller tiles keep more SMs busy on short projections.
    block_g = RELU2_Q2_BLOCK_G
    if x.numel() <= RELU2_SHORT_MAX_ELEMENTS:
        capability = torch.cuda.get_device_capability(x.device)
        block_g = RELU2_SHORT_BLOCK_G.get(capability, block_g)
    n_main = triton.cdiv(T * (H // 16), block_g)
    _relu2_q2_kernel[(n_main + _round128(T) - T,)](
        x, gs, q, sf, T, x.stride(0), H=H, BLOCK_G=block_g, KT=kt,
        NKP2=triton.next_power_of_2(kt * 4), num_warps=RELU2_Q2_WARPS,
    )  # fmt: skip
    return q, sf


def _relu2_q_fake(
    x: torch.Tensor, gs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H = x.shape
    return (
        x.new_empty((T, H // 2), dtype=torch.uint8),
        x.new_empty((_round128(T), H // 16), dtype=torch.uint8),
    )


# ----------------------------------------------------------------------------- gated RMSNorm + quant
@triton.jit
def _gnorm_sumsq8(s, XBLOCK: tl.constexpr):
    """[XBLOCK, 64] -> [XBLOCK, 8]: each lane's 8 values (e = 4 b2 + 2 b1 + b0)
    reduced as the fold's kernel reduces them (see _gnorm_q2_kernel)."""
    v = tl.reshape(s, [XBLOCK, 8, 2, 2, 2])  # (slot, lane, b2, b1, b0)
    ev, od = tl.split(v)  # b0 = 0 / 1
    ev_lo, ev_hi = tl.split(ev)  # b1 = 0 / 1
    od_lo, od_hi = tl.split(od)
    s0, s4 = tl.split(ev_lo)  # b2 = 0 / 1
    s2, s6 = tl.split(ev_hi)
    s1, s5 = tl.split(od_lo)
    s3, s7 = tl.split(od_hi)
    la = tl.fma(s0, s0, _rf._mul_rn(s2, s2))
    lb = tl.fma(s1, s1, _rf._mul_rn(s3, s3))
    lc = tl.fma(s4, s4, _rf._mul_rn(s6, s6))
    ld = tl.fma(s5, s5, _rf._mul_rn(s7, s7))
    return _rf._add_rn(_rf._add_rn(la, lc), _rf._add_rn(lb, ld))


@triton.jit(do_not_specialize=["T"])
def _gnorm_q2_kernel(
    X,
    Z,
    W,
    GS,
    Q,
    SF,
    T,
    NG: tl.constexpr,
    EPS: tl.constexpr,
    XBLOCK: tl.constexpr,
    KT: tl.constexpr,
    NKP2: tl.constexpr,
    PDL: tl.constexpr,
):
    """RMSNormGated(norm_before_gate=False, group 64) of x * silu(z) as the
    Inductor kernel triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_
    scaled_fp4_quant_silu_view_0 computes it (same expression DAG, same
    [XBLOCK, 64] tile per reduction, so the same reduction tree), then
    cvt_fp16_to_fp4 of its bf16 value instead of the store; x, z: contiguous
    [T, NG * 64] bf16, w: [NG * 64] bf16. Each element is loaded and its
    x * silu(z) computed once: the Inductor kernel loads x and z a
    second time ((index) % (W_N * T), the same elements) and recomputes the
    product for the output (tmp15 .. tmp23), the same value as tmp9. The
    reduction keeps its [XBLOCK, 64] tile with 8 lanes x 8 values per (row,
    head) slot (the layout fixes the tree), here with one or two slots per
    thread. The NVFP4 bytes come from _q4_groups_pk and leave as 32-bit words."""
    R0_BLOCK: tl.constexpr = 64
    W_N: tl.constexpr = NG * 64
    pid = tl.program_id(0)
    xnumel = T * NG
    n_main = (xnumel + XBLOCK - 1) // XBLOCK
    # The recurrence can signal before it writes the final token.
    if PDL:
        tl.extra.cuda.gdc_wait()
    if pid < n_main:
        xoffset = pid * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel
        r0_index = tl.arange(0, R0_BLOCK)[None, :]
        r0_1 = r0_index
        x0 = xindex
        tmp0 = tl.load(
            X + (r0_1 + 64 * x0), xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp2 = tl.load(
            Z + (r0_1 + 64 * x0), xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp30 = tl.load(
            W + ((r0_1 + 64 * x0) % W_N), xmask, eviction_policy="evict_last", other=0.0
        ).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tmp2.to(tl.float32)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = tmp3 / tmp7
        tmp9 = tmp1 * tmp8
        # tmp14 = sum over the slot of where(xmask, tmp9 * tmp9, 0), in the
        # order and roundings of the fold's kernel (its PTX): per lane, values
        # e = 0 .. 7 (columns 8 lane + e) -> fma(s0, s0, s2^2) + fma(s4, s4, s6^2)
        # and fma(s1, s1, s3^2) + fma(s5, s5, s7^2) (squares on the right
        # rounded), then their sum, the mask, and the 8-lane butterfly
        # (xor 4, 2, 1). Written out because LLVM's select hoisting and FMA
        # contraction there depend on the surrounding code.
        part = _gnorm_sumsq8(tmp9, XBLOCK)
        tmp13 = tl.where(xmask, part, 0)
        tmp14 = tl.sum(tmp13, 1)[:, None].to(tl.float32)
        tmp23 = tmp9
        tmp24 = tl.full([1, 1], 64.0, tl.float32)
        tmp25 = tmp14 / tmp24
        tmp26 = tl.full([1, 1], EPS, tl.float32)
        tmp27 = tmp25 + tmp26
        tmp28 = libdevice.rsqrt(tmp27)
        tmp29 = tmp23 * tmp28
        tmp31 = tmp30.to(tl.float32)
        tmp32 = tmp29 * tmp31
        tmp33 = tmp32.to(tl.float32)
        gs, rcp6, rgs = _q_params(GS)
        y = tl.reshape(tmp33.to(tl.bfloat16).to(tl.float32), [XBLOCK * 4, 16])
        sf8, word = _q4_groups_pk(y, gs, rcp6, rgs)  # [XBLOCK * 4], [XBLOCK * 4, 2]
        gi = tl.arange(0, XBLOCK * 4)
        xg = xoffset + gi // 4  # (row, head) slot of each 16-group
        mg = xg < xnumel
        row = xg // NG
        k = (xg % NG) * 4 + gi % 4  # scale-factor column
        col = k[:, None] * 8 + (tl.arange(0, 2) * 4)[None, :]
        _st_u32(Q + row[:, None] * (W_N // 2) + col, word, mg[:, None] & (col >= 0))
        _st_u8(SF + _sf_offsets(row, k, KT), sf8, mg)
    else:
        _zero_sf_row(SF, T + (pid - n_main), KT, NKP2)


GNORM_Q2_XBLOCK = 32  # 2 (row, head) slots per thread at 4 warps
GNORM_Q2_WARPS = 4
GNORM_SHORT_MAX_ELEMENTS = 2**21


def gated_norm_quant(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, gs: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H = x.shape
    assert H % 64 == 0 and x.dtype == z.dtype == weight.dtype == torch.bfloat16
    # The transcribed Inductor kernel indexes contiguous rows (no-ops here: the
    # GDP core output and the cloned gate are contiguous).
    x = x.contiguous()
    z = z.contiguous()
    q = x.new_empty((T, H // 2), dtype=torch.uint8)
    sf = x.new_empty((_round128(T), H // 16), dtype=torch.uint8)
    if T == 0:
        return q, sf
    ng = H // 64
    # One slot per thread keeps the eight-lane reduction and gives short
    # Blackwell launches twice as many programs for non-padding rows.
    xblock = GNORM_Q2_XBLOCK
    pdl = False
    if x.numel() <= GNORM_SHORT_MAX_ELEMENTS and torch.cuda.get_device_capability(
        x.device
    ) in ((10, 0), (10, 3)):
        xblock = 16
        pdl = ng in (10, 40)
    n_main = triton.cdiv(T * ng, xblock)
    _gnorm_q2_kernel[(n_main + _round128(T) - T,)](
        x, z, weight, gs, q, sf, T, NG=ng, EPS=float(eps), XBLOCK=xblock,
        KT=ng, NKP2=triton.next_power_of_2(ng * 4), num_warps=GNORM_Q2_WARPS,
        num_stages=1, PDL=pdl, launch_pdl=pdl,
    )  # fmt: skip
    return q, sf


def _gnorm_q_op(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, gs: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return gated_norm_quant(x, z, weight, gs, eps)


def _gnorm_q_fake(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, gs: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _relu2_q_fake(x, gs)


_OPS_REGISTERED = False


def register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="nemotron_shortcut_rq_resid_fused",
        op_func=_resid_q_op,
        mutates_args=[],
        fake_impl=_resid_q_fake,
    )
    direct_register_custom_op(
        op_name="nemotron_shortcut_rq_relu2_quant",
        op_func=relu2_quant,
        mutates_args=[],
        fake_impl=_relu2_q_fake,
    )
    direct_register_custom_op(
        op_name="nemotron_shortcut_rq_gated_norm_quant",
        op_func=_gnorm_q_op,
        mutates_args=[],
        fake_impl=_gnorm_q_fake,
    )
    _OPS_REGISTERED = True


register_ops()


# ----------------------------------------------------------------------------- consumer checks
def nvfp4_input_ok(linear) -> bool:
    """`linear` takes a pre-quantized NVFP4 activation (its kernel's
    input_quant_key, the same swizzled 128x4 layout as scaled_fp4_quant) with
    an unpadded K and no bias. Evaluated outside tracing (at module init: the
    key is exposed in create_weights)."""
    if linear is None:
        return False
    if getattr(linear, "bias", None) is not None:
        return False
    if _get_input_quant_key(linear) != _kNvfp4Dynamic:
        return False
    k = getattr(linear, "input_size_per_partition", None)
    return k is not None and k % 64 == 0


def fp8_static_input_ok(linear) -> bool:
    """resid_fast._fp8_prequant_ok's test for one linear: a static per-tensor
    FP8 input whose GEMM takes its scale from layer.input_scale."""
    import vllm.envs as envs

    if envs.VLLM_BATCH_INVARIANT or linear is None:
        return False
    if _get_input_quant_key(linear) != _rf._kFp8StaticTensorSym:
        return False
    qm = getattr(linear, "quant_method", None)
    kernel = getattr(qm, "kernel", None) or getattr(qm, "fp8_linear", None)
    names = list(getattr(kernel, "layer_param_names", None) or [])
    if len(names) < 3 or names[2] != "input_scale":
        return False
    return getattr(linear, "bias", None) is None


def quantized(q: torch.Tensor, sf: torch.Tensor) -> Any:
    """NVFP4 data + swizzled scale factors as the QuantizedActivation an NVFP4
    linear consumes (bf16 [T, 2 * q.shape[1]] before quantization)."""
    # Only called where nvfp4_input_ok held, which needs the model glue.
    return _QuantizedActivation(
        data=q,
        scale=sf.view(torch.float8_e4m3fn),
        orig_dtype=torch.bfloat16,
        orig_shape=q.shape[:-1] + (q.shape[-1] * 2,),
        quant_key=_kNvfp4Dynamic,
    )


def _native(op) -> bool:
    # The fused kernels transcribe the compiled native forward; a CustomOp
    # dispatched to its CUDA kernel computes differently.
    from vllm.model_executor.custom_op import CustomOp

    return isinstance(op, CustomOp) and not (
        getattr(op, "_enforce_enable", False) or op.enabled()
    )


def relu2_quant_ok(act, down_proj) -> bool:
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    inner = getattr(act, "act_fn", None)
    return (
        getattr(act, "clamp_value", None) == 16.0
        and isinstance(inner, ReLUSquaredActivation)
        and _native(inner)
        and nvfp4_input_ok(down_proj)
    )


def gated_norm_quant_ok(norm, out_proj) -> bool:
    return (
        getattr(norm, "group_size", None) == 64
        and not getattr(norm, "norm_before_gate", True)
        and getattr(norm, "activation", "swish") in ("swish", "silu")
        and _native(norm)
        and nvfp4_input_ok(out_proj)
    )


# ----------------------------------------------------------------------------- model glue
class _SpecQ(NamedTuple):
    """resid_fast._Spec plus the fold outputs (a NamedTuple: Dynamo constant)."""

    kind: str
    nread: int = 0
    la: Any = None
    na: Any = None
    eps_a: float = 1e-5
    lb: Any = None
    nb: Any = None
    eps_b: float = 1e-5
    b_mode: int = _rf.B_BF16
    scales: tuple = (None, None, None)
    r0: int = _rf.R0_DEFAULT
    a_mode: int = A_BF16
    a_q: Any = None  # NVFP4 global scale (A_NVFP4) or FP8 static scale (A_BF16_FP8)
    b_q: Any = None  # NVFP4 global scale (B_NVFP4)


def prepare(model, vllm_config) -> None:
    """Per-layer fold eligibility, decided outside tracing (model init). The FP8
    routed read is consumed inside the MoE's begin op, so only without data
    parallelism: with DP the all-gather transport routes on a side stream."""
    dp = vllm_config.parallel_config.data_parallel_size
    fc1_dp_ok = dp == 1
    for layer in model.layers:
        layer._rq_in_nvfp4 = False  # the layer's input read feeds an NVFP4 GEMM
        layer._rq_fc1_fp8 = False  # its routed read also goes FP8 to the latent fc1
        layer._rq_shared_nvfp4 = False  # its pre-MoE read feeds the shared up_proj
        layer._rq_moe_split = False  # its MoE add is left to the MoE-end kernel
        if _rf._is_shortcut(layer):
            mixer = getattr(layer, "mixer", None)
            layer._rq_in_nvfp4 = mixer is not None and nvfp4_input_ok(
                getattr(mixer, "in_proj", None)
            )
            moe = layer.moe
            layer._rq_fc1_fp8 = fc1_dp_ok and fp8_static_input_ok(moe.fc1_latent_proj)
            shared = moe.shared_experts
            layer._rq_shared_nvfp4 = shared is not None and nvfp4_input_ok(
                shared.up_proj
            )
            layer._rq_moe_split = (
                shared is not None and layer.shortcut_post_norm is None
            )
            xform: Any = getattr(moe.experts, "routed_output_transform", None)
            if hasattr(xform, "norm_quant_fp8"):
                xform.norm_quant_fp8 = fc2_q8_ok(xform.norm, xform.projection)
        elif hasattr(layer, "mixer"):
            layer._rq_in_nvfp4 = nvfp4_input_ok(layer.mixer.in_proj)
        elif hasattr(layer, "mlp"):
            layer._rq_in_nvfp4 = nvfp4_input_ok(layer.mlp.up_proj)


def _next_spec_q(model, nxt) -> _SpecQ:
    base = _rf._next_spec(model, nxt)
    a_mode, a_q, b_mode, b_q = A_BF16, None, base.b_mode, None
    if base.kind == "shortcut":
        # Not with the SDSA FP8 prequant read (its R0 512 kernel ran slower with
        # the extra FP8 output than with the separate quant).
        if nxt._rq_fc1_fp8 and base.b_mode != _rf.B_FP8X3:
            a_mode, a_q = A_BF16_FP8, nxt.moe.fc1_latent_proj.input_scale
        if base.nread >= 2 and base.b_mode == _rf.B_BF16 and nxt._rq_in_nvfp4:
            b_mode, b_q = B_NVFP4, nxt.mixer.in_proj.input_global_scale_inv
    elif base.kind == "simple" and nxt._rq_in_nvfp4:
        lin = nxt.mixer.in_proj if hasattr(nxt, "mixer") else nxt.mlp.up_proj
        a_mode, a_q = A_NVFP4, lin.input_global_scale_inv
    return _SpecQ(
        base.kind,
        base.nread,
        base.la,
        base.na,
        base.eps_a,
        base.lb,
        base.nb,
        base.eps_b,
        b_mode,
        base.scales,
        base.r0,
        a_mode,
        a_q,
        b_q,
    )


def _fused_q(streams, u1, conn1, u2, u2b, conn2, store, spec: _SpecQ):
    scales = spec.scales
    if u2b is None and spec.a_mode == A_BF16 and spec.b_mode != B_NVFP4:
        # Nothing folded at this boundary: resid_fast's own op.
        out, a, b, b1, b2 = _rf._fused(
            streams,
            u1,
            conn1,
            u2,
            conn2,
            store,
            _rf._Spec(
                spec.kind,
                spec.nread,
                spec.la,
                spec.na,
                spec.eps_a,
                spec.lb,
                spec.nb,
                spec.eps_b,
                spec.b_mode,
                spec.scales,
                spec.r0,
            ),
        )
        u8 = torch.uint8
        return (
            out,
            a,
            a.new_empty(0, dtype=torch.float8_e4m3fn),
            a.new_empty(0, dtype=u8),
            a.new_empty(0, dtype=u8),
            b,
            b1,
            b2,
            a.new_empty(0, dtype=u8),
            a.new_empty(0, dtype=u8),
        )
    return torch.ops.vllm.nemotron_shortcut_rq_resid_fused(
        streams,
        u1,
        conn1.retention_logit,
        conn1.write_logit,
        u2,
        u2b,
        conn2.retention_logit if conn2 is not None else None,
        conn2.write_logit if conn2 is not None else None,
        spec.la,
        spec.na,
        spec.lb,
        spec.nb,
        scales[0],
        scales[1],
        scales[2],
        spec.a_q,
        spec.b_q,
        store,
        spec.nread,
        spec.a_mode,
        spec.b_mode,
        float(spec.eps_a),
        float(spec.eps_b),
        float(conn1.retention_max_forget),
        int(spec.r0),
        _rf.default_bpat(spec.nread, spec.b_mode),
    )


def _read_a(spec: _SpecQ, o):
    if spec.a_mode == A_NVFP4:
        return quantized(o[3], o[4])
    if spec.a_mode == A_BF16_FP8:
        return (o[1], o[2])
    return o[1]


def _pre_from_q(spec: _SpecQ, o):
    a = _read_a(spec, o)
    if spec.kind != "shortcut" or spec.nread < 2:
        return (a, None) if spec.kind == "shortcut" else (a,)
    if spec.b_mode == B_NVFP4:
        return (a, quantized(o[8], o[9]))
    if spec.b_mode == _rf.B_FP8X3:
        return (a, (o[5], o[6], o[7]))
    return (a, o[5])


def _layer_fast_q(layer, streams, pre, spec: _SpecQ, store: bool):
    if _rf._is_shortcut(layer):
        routed, mixer_in = pre
        routed8 = None
        if isinstance(routed, tuple):
            routed, routed8 = routed
        if routed is None:
            norm = layer.shortcut_input_layernorm
            routed = norm(layer.shortcut_read(streams).to(norm.weight.dtype))
        if mixer_in is None:
            mixer_in = layer.mixer_residual_connection.read(
                streams, layer.input_layernorm
            )
        if routed8 is not None:
            dispatch = layer.moe.begin_staged(routed, fc1_input_fp8=routed8)
        else:
            dispatch = layer.moe.begin_staged(routed)
        if isinstance(mixer_in, tuple):
            projections = _rf._sdsa_prequant_projections(layer, mixer_in)
        else:
            projections = layer.mixer_projections(mixer_in)
        dispatch = layer.moe.receive_staged(dispatch, projections)
        mixer_out = layer.mix(*projections)
        mconn, econn = layer.mixer_residual_connection, layer.moe_residual_connection
        pre_moe = layer.pre_moe_layernorm
        shared_q = layer._rq_shared_nvfp4
        moe_spec = _SpecQ(
            "simple",
            1,
            econn.read_logit,
            pre_moe.weight,
            pre_moe.variance_epsilon,
            a_mode=A_NVFP4 if shared_q else A_BF16,
            a_q=layer.moe.shared_experts.up_proj.input_global_scale_inv
            if shared_q
            else None,
        )
        o = _fused_q(streams, mixer_out, mconn, None, None, None, False, moe_spec)
        shared_in = _read_a(moe_spec, o)
        combine = layer.moe.run_staged_experts(dispatch, o[0])
        if layer._rq_moe_split:
            shared_out, routed_out = layer.moe.finish_staged_split(
                combine, shared_in, routed
            )
            o = _fused_q(
                streams, mixer_out, mconn, shared_out, routed_out, econn, store, spec
            )
        else:
            moe_out = layer.moe.finish_staged(combine, shared_in, routed)
            if layer.shortcut_post_norm is not None:
                moe_out = layer.shortcut_post_norm(moe_out)
            o = _fused_q(streams, mixer_out, mconn, moe_out, None, econn, store, spec)
    else:
        x = pre[0]
        if x is None:
            x = layer.residual_connection.read(streams, layer.input_layernorm)
        if hasattr(layer, "mixer"):
            u = layer.mixer(x)
        elif hasattr(layer, "mlp"):
            u = layer.mlp(x)
        else:
            u = layer.self_attn(x)
        o = _fused_q(
            streams, u, layer.residual_connection, None, None, None, store, spec
        )
    return o[0], _pre_from_q(spec, o)


def forward_backbone(
    model, streams: torch.Tensor, aux_hidden_states: list[torch.Tensor]
) -> torch.Tensor:
    """resid_fast.forward_backbone with the folds."""
    return _rf.forward_backbone(
        model, streams, aux_hidden_states, _next_spec_q, _layer_fast_q
    )


# ----------------------------------------------------------------------------- latent fc2 norm + quant
def fc2_q8_ok(norm, projection) -> bool:
    """The routed output transform's norm is an RMSNorm that today runs vLLM's C
    kernel (bf16 weight, no variance-size override) and its projection takes a
    static per-tensor FP8 input (fp8_static_input_ok). Model init."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.platforms import current_platform

    if not isinstance(norm, RMSNorm) or not fp8_static_input_ok(projection):
        return False
    has_op = hasattr(torch.ops._C, "rms_norm_static_fp8_quant")
    return (
        has_op
        and current_platform.is_cuda()
        and current_platform.fp8_dtype() == torch.float8_e4m3fn
        and norm.has_weight
        and norm.pass_weight
        and norm.variance_size_override is None
        and norm.weight.dtype == torch.bfloat16
    )


def fc2_q8_input_ok(norm, x: torch.Tensor) -> bool:
    """Per call: the input today's vllm_c rms_norm takes (2-D, unit stride in the
    last dim, the weight's dtype), with at least one row."""
    return (
        x.dim() == 2
        and x.shape[0] > 0
        and x.stride(-1) == 1
        and x.dtype == norm.weight.dtype
    )


def fc2_norm_quant_project(
    norm, projection, sc: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """Norm + the projection's static FP8 input quant in one kernel with scale
    `sc` (fc2_c_scale), then the projection's FP8 GEMM on the pre-quantized
    input (as the FP8 routed read)."""
    s = projection.input_scale
    # Only used where fp8_static_input_ok held, which needs the model glue.
    q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    torch.ops._C.rms_norm_static_fp8_quant(
        q, x, norm.weight.data, sc, norm.variance_epsilon
    )
    qa = _QuantizedActivation(
        data=q,
        scale=s,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=_rf._kFp8StaticTensorSym,
    )
    y = projection(qa)[0]
    return y


@triton.jit
def _inductor_rcp_kernel(S, OUT, N, BLOCK: tl.constexpr):
    # Inductor's QuantFP8 reciprocal, as compiled: tl.full(1.0) / s (Triton lowers an
    # f32 divide to div.full.f32, not the IEEE div.rn.f32 of nvcc's `1.0f / s`).
    i = tl.arange(0, BLOCK)
    m = i < N
    tmp3 = tl.load(S + i, m, other=1.0)
    tmp4 = tl.full([BLOCK], 1.0, tl.float32)
    tl.store(OUT + i, tmp4 / tmp3, m)


def inductor_reciprocal(s: torch.Tensor) -> torch.Tensor:
    s = s.reshape(-1).float().contiguous()
    out = torch.empty_like(s)
    _inductor_rcp_kernel[(1,)](
        s, out, s.numel(), BLOCK=triton.next_power_of_2(max(s.numel(), 16))
    )
    return out


def c_scale_for(inv: float) -> float | None:
    """A float32 s' whose IEEE `1.0f / s'` (rms_norm_static_fp8_quant's scale_inv) is
    exactly `inv` (float32), or None."""
    import numpy as np

    t = np.float32(inv)
    if not np.isfinite(t) or t <= 0:
        return None
    c = np.float32(1.0 / np.float64(t))
    cands = [c]
    up = dn = c
    for _ in range(8):
        up = np.nextafter(up, np.float32(np.inf), dtype=np.float32)
        dn = np.nextafter(dn, np.float32(0), dtype=np.float32)
        cands += [up, dn]
    for c in cands:
        if np.float32(1.0) / c == t:
            return float(c)
    return None


def fc2_c_scale(projection, held: torch.Tensor | None) -> torch.Tensor | None:
    """The scale handed to rms_norm_static_fp8_quant so that its `1.0f / s'` equals
    the reciprocal today's compiled QuantFP8 computes; the GEMM keeps input_scale.
    Computed after each load (one sync). None: no such s', today's path. If the
    fused kernel already holds a scale (`held`), it stays fused: a reloaded scale
    without an exact s' gets the nearest one (its reciprocal one ulp off)."""
    import numpy as np

    s = projection.input_scale
    if s.numel() != 1 or s.dtype != torch.float32:
        inv, c = None, None
    else:
        inv = float(inductor_reciprocal(s).item())
        c = c_scale_for(inv)
    if c is None and held is not None:
        if inv is None or not np.isfinite(inv) or inv <= 0:
            raise ValueError(f"latent fc2: no fused FP8 scale for input scale {s}")
        c = float(np.float32(1.0 / np.float64(np.float32(inv))))
        logger.warning_once(
            "latent fc2 norm + quant: a reloaded input scale has no exact fused "
            "scale; using the nearest one"
        )
    logger.debug(
        "latent fc2 norm + quant: %s compiled reciprocal %r, kernel scale %r",
        getattr(projection, "prefix", "?"),
        inv,
        c,
    )
    if c is None:
        return None
    return torch.tensor([c], dtype=torch.float32, device=s.device)
