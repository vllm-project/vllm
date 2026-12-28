# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut wide-residual fast path (on wherever `model_supported` allows).

The wide residual keeps 3 FP32 streams `X[T, 3, H]` (H = hidden size). Every block
reads `RMSNorm(sum_k sigmoid(r_k) X_k)` and writes
`X_k <- (1 - 0.1 sigmoid(-g_k)) X_k + 2 sigmoid(w_k) U`. Under torch.compile
Inductor turns these into 4 full passes over the FP32 streams per shortcut-MoE
block (mixer write, a re-computing MoE read, MoE write, next-block reads), plus
FP32 scratch buffers for every read sum (the `mv` decomposition), and it has to
materialize the mixer-written streams because `moe_staged_experts` declares
them mutated (an ordering token).

This module fuses one block boundary into one kernel (one CTA per token row):

* `write(s)`: up to two chained stream writes (`U1` then `U2`),
* optional store of the resulting streams,
* up to two reads of the result (read A -> BF16, read B -> BF16, three FP8
  tensors with static per-tensor scales, or FP32), each with its RMSNorm.

Bit-identity contract: every output equals, bit for bit,
what the Inductor kernels of the compiled baseline compute:

* per-element arithmetic is written as the same Triton expression DAG as the
  Inductor kernels (same operand order, so LLVM forms the same FMAs:
  `Y = fma(U, 2 sig(w), X (1 - 0.1 sig(-g)))`, read sum
  `fma(x2, f2, fma(x0, f0, x1 f1))`, `acc = fma(s, s, acc)`);
* the RMS sum of squares uses Inductor's looped-reduction structure (XBLOCK=1,
  `R0_BLOCK` lanes, 8 warps, masked `where` accumulation, then `tl.sum`)
  with the `R0_BLOCK` Inductor's autotuner picked for the replaced kernel, so
  Triton emits the same layout and reduction tree;
* like Inductor (`codegen_upcast_to_fp32`) the norm input and the
  `x * rsqrt(mean + eps)` product stay FP32; only the stored outputs round.

`T` is never specialized (Inductor compiles these kernels for a dynamic
`s72`), and all pointers must be 16-byte aligned (Inductor's
`copy_if_misaligned` contract), so the compiled variant does not depend on the
batch size.
"""

import os
from typing import Any, NamedTuple

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation as _QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticTensorSym as _kFp8StaticTensorSym,
)
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

# Inductor's autotuned R0_BLOCK of the kernels this path replaces (identical in
# every cached compile checked): 1024 everywhere except
# the GDP -> SDSA-shortcut boundary (reads with FP8 outputs), which uses 512.
R0_DEFAULT = 1024
R0_FP8 = 512

# The kernels tile a row in R0_BLOCK chunks and keep the summation order of
# the Inductor kernels above, which assumes at least one full R0_DEFAULT chunk
# per row: narrower rows are not supported.
MIN_HIDDEN_SIZE = R0_DEFAULT


def check_hidden_size(hidden_size: int) -> None:
    """Raise unless the fused wide-residual kernels support `hidden_size`."""
    if hidden_size < MIN_HIDDEN_SIZE:
        raise ValueError(
            "the fused wide-residual kernels need hidden_size >= "
            f"{MIN_HIDDEN_SIZE}, got {hidden_size}"
        )


B_BF16, B_FP8X3 = 0, 1

# Per-lane sum-of-squares order of read B (see _sumsq_step). Inductor computes
# read B of its 2-read kernels in a separate pass that LLVM fully unrolls and
# SLP-vectorizes; the resulting order (from the production SASS) is PAT 1 for the
# BF16+BF16 kernel (R0 1024) and PAT 2 for the BF16+3xFP8 kernel (R0 512).
PAT_ROLLED, PAT_PAIR, PAT_PAIR_ODD = 0, 1, 2
BPAT_BF16 = PAT_PAIR
BPAT_FP8 = PAT_PAIR_ODD


def default_bpat(nread: int, b_mode: int) -> int:
    if nread < 2:
        return PAT_ROLLED
    return BPAT_FP8 if b_mode == B_FP8X3 else BPAT_BF16


# ----------------------------------------------------------------------------- Triton
# The helpers below transcribe the Inductor kernels statement by statement (same
# tmp ordering), because LLVM's FMA contraction depends on the expression DAG.


@triton.jit
def _ld_scalar(ptr, k: tl.constexpr):
    t = tl.load(ptr + k).to(tl.float32)
    return tl.broadcast_to(t, [1, 1])


@triton.jit
def _retention(ptr, k: tl.constexpr, FORGET: tl.constexpr):
    tmp2 = _ld_scalar(ptr, k)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = -tmp3
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tl.full([1, 1], FORGET, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp8 - tmp7
    return tmp9


@triton.jit
def _write_gain(ptr, k: tl.constexpr):
    tmp14 = _ld_scalar(ptr, k)
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tl.sigmoid(tmp15)
    tmp17 = tl.full([1, 1], 2.0, tl.float32)
    tmp18 = tmp16 * tmp17
    return tmp18


@triton.jit
def _read_gain(ptr, k: tl.constexpr):
    tmp2 = _ld_scalar(ptr, k)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tl.sigmoid(tmp3)
    return tmp4


@triton.jit
def _write(x, u, ret, gain):
    # Inductor: tmp10 = x * ret ; tmp19 = tl.fma(u, gain, tmp10)
    tmp10 = x * ret
    tmp19 = tl.fma(u, gain, tmp10)
    return tmp19


@triton.jit
def _mix(a0, a1, a2, f0, f1, f2):
    # Inductor (mv over 3 streams, unrolled): ((a0 f0) + (a1 f1)) + (a2 f2)
    tmp5 = a0 * f0
    tmp11 = a1 * f1
    tmp12 = tmp5 + tmp11
    tmp18 = a2 * f2
    tmp19 = tmp12 + tmp18
    return tmp19


@triton.jit
def _rstd(acc, HF: tl.constexpr, EPS: tl.constexpr):
    tmp43 = tl.sum(acc, 1)[:, None]
    tmp46 = tl.full([1, 1], HF, tl.float32)
    tmp47 = tmp43 / tmp46
    tmp48 = tl.full([1, 1], EPS, tl.float32)
    tmp49 = tmp47 + tmp48
    tmp50 = libdevice.rsqrt(tmp49)
    return tmp50


if os.environ.get("TRITON_INTERPRET", "0") == "1":

    @triton.jit
    def _mul_rn(a, b):
        return a * b

    @triton.jit
    def _add_rn(a, b):
        return a + b

else:

    @triton.jit
    def _mul_rn(a, b):
        # Rounded product that LLVM/ptxas can never contract into an FMA.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )


@triton.jit
def _sumsq_step(
    s, acc, pend, m, r0_offset, odd, R0_BLOCK: tl.constexpr, PAT: tl.constexpr
):
    """One chunk of a read's per-lane sum of squares, in the exact order of the
    Inductor kernel being replaced.

    PAT 0: rolled loop (read computed in Inductor's first pass):
           acc = fma(s_c, s_c, acc) for every chunk c.
    PAT 1: Inductor's separate, fully unrolled + SLP-vectorized pass (2-read
           kernels, R0 1024): acc = (s0*s0 + s1*s1) [two rounded products,
           unfused add], then fma for c >= 2.
    PAT 2: same pass at R0 512 (GDP -> SDSA kernel): even lanes as PAT 1; odd
           lanes acc = fma(s0, s0, s1*s1), then + s2*s2 (unfused), then fma.
    """
    f = tl.fma(s, s, acc)
    if PAT == 0:
        new = f
    else:
        c0 = r0_offset == 0
        c1 = r0_offset == R0_BLOCK
        q = _mul_rn(s, s)
        p = _add_rn(acc, q)
        even = tl.where(c0, q, tl.where(c1, p, f))
        if PAT == 1:
            new = even
        else:
            c2 = r0_offset == 2 * R0_BLOCK
            g = tl.fma(pend, pend, q)
            oddv = tl.where(c0, tl.zeros_like(q), tl.where(c1, g, tl.where(c2, p, f)))
            new = tl.where(odd, oddv, even)
            pend = tl.where(c0, s, pend)
    acc = tl.where(m, new, acc)
    return acc, pend


@triton.jit
def _fp8_static(v, scale_ptr):
    # Inductor (QuantFP8 static, native): v * (1 / s), clamp +-448, to e4m3
    s = tl.broadcast_to(tl.load(scale_ptr + 0), [1, 1])
    one = tl.full([1, 1], 1.0, tl.float32)
    inv = one / s
    t = v * inv
    t = tl.maximum(t, tl.full([1, 1], -448.0, tl.float32), tl.PropagateNan.ALL)
    t = tl.minimum(t, tl.full([1, 1], 448.0, tl.float32), tl.PropagateNan.ALL)
    return t.to(tl.float8e4nv)


@triton.jit
def _load_streams(
    X,
    U1,
    U2,
    OUT,
    idx,
    xs,
    m,
    r1_0,
    r1_1,
    r1_2,
    g1_0,
    g1_1,
    g1_2,
    r2_0,
    r2_1,
    r2_2,
    g2_0,
    g2_1,
    g2_2,
    H: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    FROM_OUT: tl.constexpr,
    POLICY: tl.constexpr,
):
    S: tl.constexpr = 3 * H
    if FROM_OUT:
        a0 = tl.load(OUT + (idx + S * xs), m, eviction_policy=POLICY, other=0.0)
        a1 = tl.load(OUT + (H + idx + S * xs), m, eviction_policy=POLICY, other=0.0)
        a2 = tl.load(OUT + (2 * H + idx + S * xs), m, eviction_policy=POLICY, other=0.0)
    else:
        a0 = tl.load(X + (idx + S * xs), m, eviction_policy=POLICY, other=0.0)
        a1 = tl.load(X + (H + idx + S * xs), m, eviction_policy=POLICY, other=0.0)
        a2 = tl.load(X + (2 * H + idx + S * xs), m, eviction_policy=POLICY, other=0.0)
        if HAS_U1:
            u1 = tl.load(U1 + (idx + H * xs), m, eviction_policy=POLICY, other=0.0)
            u1 = u1.to(tl.float32)
            a0 = _write(a0, u1, r1_0, g1_0)
            a1 = _write(a1, u1, r1_1, g1_1)
            a2 = _write(a2, u1, r1_2, g1_2)
        if HAS_U2:
            u2 = tl.load(U2 + (idx + H * xs), m, eviction_policy=POLICY, other=0.0)
            u2 = u2.to(tl.float32)
            a0 = _write(a0, u2, r2_0, g2_0)
            a1 = _write(a1, u2, r2_1, g2_1)
            a2 = _write(a2, u2, r2_2, g2_2)
    return a0, a1, a2


@triton.jit(do_not_specialize=["T"])
def _nemotron_shortcut_resid_kernel(
    X,
    U1,
    U2,
    OUT,
    RET1,
    GAIN1,
    RET2,
    GAIN2,
    LA,
    NA,
    OA,
    LB,
    NB,
    OB,
    OB1,
    OB2,
    SB0,
    SB1,
    SB2,
    T,
    H: tl.constexpr,
    HF: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    FORGET: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE: tl.constexpr,
    NREAD: tl.constexpr,
    B_MODE: tl.constexpr,
    B_PAT: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
):
    S: tl.constexpr = 3 * H
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < T
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    x0 = xindex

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
        r1_0 = _retention(RET1, 0, FORGET)
        r1_1 = _retention(RET1, 1, FORGET)
        r1_2 = _retention(RET1, 2, FORGET)
        g1_0 = _write_gain(GAIN1, 0)
        g1_1 = _write_gain(GAIN1, 1)
        g1_2 = _write_gain(GAIN1, 2)
    if HAS_U2:
        r2_0 = _retention(RET2, 0, FORGET)
        r2_1 = _retention(RET2, 1, FORGET)
        r2_2 = _retention(RET2, 2, FORGET)
        g2_0 = _write_gain(GAIN2, 0)
        g2_1 = _write_gain(GAIN2, 1)
        g2_2 = _write_gain(GAIN2, 2)
    fa0 = zero
    fa1 = zero
    fa2 = zero
    fb0 = zero
    fb1 = zero
    fb2 = zero
    if NREAD >= 1:
        fa0 = _read_gain(LA, 0)
        fa1 = _read_gain(LA, 1)
        fa2 = _read_gain(LA, 2)
    if NREAD >= 2:
        fb0 = _read_gain(LB, 0)
        fb1 = _read_gain(LB, 1)
        fb2 = _read_gain(LB, 2)

    # Pass 1: streams (+ store), sums of squares of the reads.
    acc_a = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    acc_b = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    pend_a = acc_a
    pend_b = acc_b
    odd = (r0_base % 2) == 1
    for r0_offset in tl.range(0, H, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < H
        m = r0_mask & xmask
        a0, a1, a2 = _load_streams(
            X,
            U1,
            U2,
            OUT,
            r0_index,
            x0,
            m,
            r1_0,
            r1_1,
            r1_2,
            g1_0,
            g1_1,
            g1_2,
            r2_0,
            r2_1,
            r2_2,
            g2_0,
            g2_1,
            g2_2,
            H,
            HAS_U1,
            HAS_U2,
            False,
            "evict_last",
        )
        if STORE:
            tl.store(OUT + (r0_index + S * x0), a0, m)
            tl.store(OUT + (H + r0_index + S * x0), a1, m)
            tl.store(OUT + (2 * H + r0_index + S * x0), a2, m)
        if NREAD >= 1:
            sa = _mix(a0, a1, a2, fa0, fa1, fa2)
            sa = tl.broadcast_to(sa.to(tl.float32), [XBLOCK, R0_BLOCK])
            acc_a, pend_a = _sumsq_step(
                sa, acc_a, pend_a, m, r0_offset, odd, R0_BLOCK, 0
            )
        if NREAD >= 2:
            sb = _mix(a0, a1, a2, fb0, fb1, fb2)
            sb = tl.broadcast_to(sb.to(tl.float32), [XBLOCK, R0_BLOCK])
            acc_b, pend_b = _sumsq_step(
                sb, acc_b, pend_b, m, r0_offset, odd, R0_BLOCK, B_PAT
            )

    if NREAD >= 1:
        rstd_a = _rstd(acc_a, HF, EPS_A)
        rstd_b = rstd_a
        if NREAD >= 2:
            rstd_b = _rstd(acc_b, HF, EPS_B)
        # Pass 2: normalize. Streams come back from the just-written OUT (L2) or
        # are recomputed from the inputs; both are the same FP32 values.
        for r0_offset in tl.range(0, H, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < H
            m = r0_mask & xmask
            tl.debug_barrier()
            a0, a1, a2 = _load_streams(
                X,
                U1,
                U2,
                OUT,
                r0_index,
                x0,
                m,
                r1_0,
                r1_1,
                r1_2,
                g1_0,
                g1_1,
                g1_2,
                r2_0,
                r2_1,
                r2_2,
                g2_0,
                g2_1,
                g2_2,
                H,
                HAS_U1,
                HAS_U2,
                STORE,
                "evict_first",
            )
            sa = _mix(a0, a1, a2, fa0, fa1, fa2)
            wa = tl.load(
                NA + r0_index, r0_mask, eviction_policy="evict_last", other=0.0
            )
            wa = wa.to(tl.float32)
            na = sa * rstd_a
            na = na.to(tl.float32)
            oa = na * wa
            tl.store(OA + (r0_index + H * x0), oa, m)
            if NREAD >= 2:
                sb = _mix(a0, a1, a2, fb0, fb1, fb2)
                wb = tl.load(
                    NB + r0_index, r0_mask, eviction_policy="evict_last", other=0.0
                )
                wb = wb.to(tl.float32)
                nb = sb * rstd_b
                nb = nb.to(tl.float32)
                ob = nb * wb
                if B_MODE == 1:
                    ob = ob.to(tl.float32)
                    tl.store(OB + (r0_index + H * x0), _fp8_static(ob, SB0), m)
                    tl.store(OB1 + (r0_index + H * x0), _fp8_static(ob, SB1), m)
                    tl.store(OB2 + (r0_index + H * x0), _fp8_static(ob, SB2), m)
                else:
                    tl.store(OB + (r0_index + H * x0), ob, m)


# ----------------------------------------------------------------------------- small T
# small-T residual (only with fused residual): at small T (one wave of
# one-row CTAs) the loop kernel above is latency-bound. Pass 1 and pass 2 are
# 2 x 6 (R0 1024) or 2 x 11 (R0 512) serially dependent global round trips
# (rolled loops, num_stages=1), and pass 2 reloads the just-stored streams.
# The kernel below has the same one-row CTA, R0_BLOCK lane layout, 8 warps and
# reduction (tl.sum of the same [1, R0_BLOCK] accumulator), but it is fully
# unrolled over the chunks and keeps the row in registers: the whole row is
# requested up front (L1 prefetches, then the loads; about one round trip) and
# pass 2 runs from registers. T is the padded batch size, so the kernel choice
# (pick_impl) is fixed per captured CUDA graph size.
#
# Unrolling exposes the chunks to LLVM's SLP vectorizer, which can pack products
# across chunks and so change which multiply-adds get contracted into FMAs (the
# effect behind PAT 1/2). So every rounding step of the per-element arithmetic
# is explicit here: tl.fma where the loop kernel's LLVM contracts, inline-PTX
# mul.rn / add.rn (which are never contracted) where it rounds separately. The
# remaining plain ops (sigmoid, the norm multiplies, the FP8 scaling and the
# reduction tree) contain no multiply-add to contract.
# Largest padded T that takes the small-T kernel (inclusive).
SMALLT_MAX = 65536
# Programmatic dependent launch (PDL) for the small-T kernel: the parameter
# loads and coefficient math run before griddepcontrol.wait, and the kernel
# triggers launch_dependents once its last activation load has been consumed
# (after the RMS reductions), so the next kernel's launch overlaps the stores.
# Largest padded T that launches the small-T kernel with PDL (inclusive); above
# it the small-T kernel launches without PDL (in the kernel benchmark PDL is
# faster at T=128 but slower at T>=640).
SMALLT_PDL_MAX = 128


if os.environ.get("TRITON_INTERPRET", "0") == "1":
    # The CPU interpreter has no inline asm; these are scheduling-only.

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_launch_dependents_after(v):
        pass

    @triton.jit
    def _prefetch_l1(ptrs, m):
        pass

else:

    @triton.jit
    def _gdc_wait():
        # = triton.language.extra.cuda.gdc_wait: a side-effecting asm, so LLVM
        # hoists no load above it, and ptxas treats it as a memory barrier.
        tl.inline_asm_elementwise(
            "griddepcontrol.wait; // dummy $0",
            "=r",
            [],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _gdc_launch_dependents_after(v):
        # launch_dependents placed after v (the last rstd, which needs every
        # activation load of this CTA). v is only named in a PTX comment, so the
        # placement relies on program order; the SASS has it after the reductions.
        tl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; // dummy $0 $1",
            "=r,f",
            [v],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _prefetch_l1(ptrs, m):
        # prefetch.global.L1 of every element's address (m: int32 mask). One
        # request per element, so the lines covered do not depend on the layout
        # Triton gives this (non-memory) op: with the default [1, 1] layout each
        # warp instruction asks for one line.
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L1 [$1]; }",
            "=r,l,r",
            [ptrs, m],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _row_ptrs(
    X, U1, U2, x0, r0_base, H: tl.constexpr, R0_BLOCK: tl.constexpr, NCH: tl.constexpr
):
    """Per chunk: (3 stream pointers, U1 / U2 pointers, lane mask)."""
    S: tl.constexpr = 3 * H
    ptr_t = ()
    for c in tl.static_range(NCH):
        r0_index = c * R0_BLOCK + r0_base
        px = X + (r0_index + S * x0)
        pu = r0_index + H * x0
        ptr_t = ptr_t + ((px, px + H, px + 2 * H, U1 + pu, U2 + pu, r0_index < H),)  # type: ignore[assignment]
    return ptr_t


@triton.jit
def _prefetch_row(ptr_t, HAS_U1: tl.constexpr, HAS_U2: tl.constexpr, NCH: tl.constexpr):
    # ptxas interleaves the unrolled loads with their consumers (to bound
    # register pressure), which would serialize several L2 round trips. L1
    # prefetches have no destination register, so they all issue up front and
    # the later loads hit L1. Performance hint only: values are unchanged.
    for c in tl.static_range(NCH):
        p0, p1, p2, pu1, pu2, m = ptr_t[c]
        mi = m.to(tl.int32)
        _prefetch_l1(p0, mi)
        _prefetch_l1(p1, mi)
        _prefetch_l1(p2, mi)
        if HAS_U1:
            _prefetch_l1(pu1, mi)
        if HAS_U2:
            _prefetch_l1(pu2, mi)


@triton.jit
def _retention_x(ptr, k: tl.constexpr, FORGET: tl.constexpr):
    # _retention with its contraction written out:
    # 1 - FORGET * sig(-g) is contracted to fma(sig(-g), -FORGET, 1).
    tmp2 = _ld_scalar(ptr, k)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = -tmp3
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tl.full([1, 1], -FORGET, tl.float32)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    return tl.fma(tmp5, tmp6, tmp8)


@triton.jit
def _write_x(x, u, ret, gain):
    # _write: fma(u, gain, round(x * ret))
    return tl.fma(u, gain, _mul_rn(x, ret))


@triton.jit
def _mix_x(a0, a1, a2, f0, f1, f2):
    # _mix as LLVM contracts it: fma(a2, f2, fma(a0, f0, round(a1 * f1)))
    return tl.fma(a2, f2, tl.fma(a0, f0, _mul_rn(a1, f1)))


@triton.jit
def _sumsq_static(s, acc, pend, m, c: tl.constexpr, odd, PAT: tl.constexpr):
    """_sumsq_step for a compile-time chunk index c (the same per-lane orders)."""
    if PAT == 0:
        new = tl.fma(s, s, acc)
    else:
        if c == 0:
            even = _mul_rn(s, s)
        elif c == 1:
            even = _add_rn(acc, _mul_rn(s, s))
        else:
            even = tl.fma(s, s, acc)
        if PAT == 1:
            new = even
        else:
            if c == 0:
                oddv = tl.zeros_like(s)
                pend = s
            elif c == 1:
                oddv = tl.fma(pend, pend, _mul_rn(s, s))
            elif c == 2:
                oddv = _add_rn(acc, _mul_rn(s, s))
            else:
                oddv = tl.fma(s, s, acc)
            new = tl.where(odd, oddv, even)
    acc = tl.where(m, new, acc)
    return acc, pend


@triton.jit
def _fp8_static_v(v, s):
    # _fp8_static with the scale already loaded
    one = tl.full([1, 1], 1.0, tl.float32)
    inv = one / s
    t = v * inv
    t = tl.maximum(t, tl.full([1, 1], -448.0, tl.float32), tl.PropagateNan.ALL)
    t = tl.minimum(t, tl.full([1, 1], 448.0, tl.float32), tl.PropagateNan.ALL)
    return t.to(tl.float8e4nv)


@triton.jit(do_not_specialize=["T"])
def _nemotron_shortcut_resid_smallt_kernel(
    X,
    U1,
    U2,
    OUT,
    RET1,
    GAIN1,
    RET2,
    GAIN2,
    LA,
    NA,
    OA,
    LB,
    NB,
    OB,
    OB1,
    OB2,
    SB0,
    SB1,
    SB2,
    T,
    H: tl.constexpr,
    HF: tl.constexpr,
    EPS_A: tl.constexpr,
    EPS_B: tl.constexpr,
    FORGET: tl.constexpr,
    HAS_U1: tl.constexpr,
    HAS_U2: tl.constexpr,
    STORE: tl.constexpr,
    NREAD: tl.constexpr,
    B_MODE: tl.constexpr,
    B_PAT: tl.constexpr,
    XBLOCK: tl.constexpr,
    R0_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    S: tl.constexpr = 3 * H
    NCH: tl.constexpr = (H + R0_BLOCK - 1) // R0_BLOCK
    # The grid is exactly (T,), so the loop kernel's row mask (xindex < T) is
    # always true; dropping it changes no value (where(true, a, b) == a) and
    # leaves only the tail chunk's lane mask.
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    x0 = xindex
    tl.static_assert(XBLOCK == 1)
    ptr_t = _row_ptrs(X, U1, U2, x0, r0_base, H, R0_BLOCK, NCH)
    if not USE_PDL:
        _prefetch_row(ptr_t, HAS_U1, HAS_U2, NCH)

    # ---- prologue: parameters only (no kernel writes them), so under PDL this
    # overlaps the tail of the previous kernel.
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
        r1_0 = _retention_x(RET1, 0, FORGET)
        r1_1 = _retention_x(RET1, 1, FORGET)
        r1_2 = _retention_x(RET1, 2, FORGET)
        g1_0 = _write_gain(GAIN1, 0)
        g1_1 = _write_gain(GAIN1, 1)
        g1_2 = _write_gain(GAIN1, 2)
    if HAS_U2:
        r2_0 = _retention_x(RET2, 0, FORGET)
        r2_1 = _retention_x(RET2, 1, FORGET)
        r2_2 = _retention_x(RET2, 2, FORGET)
        g2_0 = _write_gain(GAIN2, 0)
        g2_1 = _write_gain(GAIN2, 1)
        g2_2 = _write_gain(GAIN2, 2)
    fa0 = zero
    fa1 = zero
    fa2 = zero
    fb0 = zero
    fb1 = zero
    fb2 = zero
    if NREAD >= 1:
        fa0 = _read_gain(LA, 0)
        fa1 = _read_gain(LA, 1)
        fa2 = _read_gain(LA, 2)
    if NREAD >= 2:
        fb0 = _read_gain(LB, 0)
        fb1 = _read_gain(LB, 1)
        fb2 = _read_gain(LB, 2)
    sc0 = zero
    sc1 = zero
    sc2 = zero
    if NREAD >= 2:  # noqa: SIM102 (constexpr branches in a Triton kernel)
        if B_MODE == 1:
            sc0 = tl.broadcast_to(tl.load(SB0 + 0), [1, 1])
            sc1 = tl.broadcast_to(tl.load(SB1 + 0), [1, 1])
            sc2 = tl.broadcast_to(tl.load(SB2 + 0), [1, 1])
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
        _gdc_wait()
        _prefetch_row(ptr_t, HAS_U1, HAS_U2, NCH)

    # ---- every activation load up front (one round trip).
    ld_t = ()
    for c in tl.static_range(NCH):
        p0, p1, p2, pu1, pu2, m = ptr_t[c]
        a0 = tl.load(p0, m, other=0.0)
        a1 = tl.load(p1, m, other=0.0)
        a2 = tl.load(p2, m, other=0.0)
        u1 = a0
        u2 = a0
        if HAS_U1:
            u1 = tl.load(pu1, m, other=0.0)
        if HAS_U2:
            u2 = tl.load(pu2, m, other=0.0)
        ld_t = ld_t + ((a0, a1, a2, u1, u2),)  # type: ignore[assignment]

    # ---- writes (+ store), read sums, per-lane sums of squares.
    acc_a = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    acc_b = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    pend_b = acc_b
    odd = (r0_base % 2) == 1
    sa_t = ()
    sb_t = ()
    for c in tl.static_range(NCH):
        r0_index = c * R0_BLOCK + r0_base
        m = r0_index < H
        a0, a1, a2, u1, u2 = ld_t[c]
        if HAS_U1:
            u1 = u1.to(tl.float32)
            a0 = _write_x(a0, u1, r1_0, g1_0)
            a1 = _write_x(a1, u1, r1_1, g1_1)
            a2 = _write_x(a2, u1, r1_2, g1_2)
        if HAS_U2:
            u2 = u2.to(tl.float32)
            a0 = _write_x(a0, u2, r2_0, g2_0)
            a1 = _write_x(a1, u2, r2_1, g2_1)
            a2 = _write_x(a2, u2, r2_2, g2_2)
        if STORE:
            tl.store(OUT + (r0_index + S * x0), a0, m)
            tl.store(OUT + (H + r0_index + S * x0), a1, m)
            tl.store(OUT + (2 * H + r0_index + S * x0), a2, m)
        if NREAD >= 1:
            sa = _mix_x(a0, a1, a2, fa0, fa1, fa2)
            acc_a = tl.where(m, tl.fma(sa, sa, acc_a), acc_a)
            sa_t = sa_t + (sa,)  # type: ignore[assignment]
        if NREAD >= 2:
            sb = _mix_x(a0, a1, a2, fb0, fb1, fb2)
            acc_b, pend_b = _sumsq_static(sb, acc_b, pend_b, m, c, odd, B_PAT)
            sb_t = sb_t + (sb,)  # type: ignore[assignment]

    # ---- norms (the same tl.sum tree as the loop kernel), outputs from registers.
    if NREAD >= 1:
        rstd_a = _rstd(acc_a, HF, EPS_A)
        rstd_b = rstd_a
        if NREAD >= 2:
            rstd_b = _rstd(acc_b, HF, EPS_B)
        if USE_PDL:
            _gdc_launch_dependents_after(rstd_b)
        for c in tl.static_range(NCH):
            r0_index = c * R0_BLOCK + r0_base
            m = r0_index < H
            wa = wa_t[c].to(tl.float32)  # type: ignore[var-annotated]
            na = sa_t[c] * rstd_a
            na = na.to(tl.float32)
            oa = na * wa
            tl.store(OA + (r0_index + H * x0), oa, m)
            if NREAD >= 2:
                wb = wb_t[c].to(tl.float32)
                nb = sb_t[c] * rstd_b
                nb = nb.to(tl.float32)
                ob = nb * wb
                if B_MODE == 1:
                    ob = ob.to(tl.float32)
                    tl.store(OB + (r0_index + H * x0), _fp8_static_v(ob, sc0), m)
                    tl.store(OB1 + (r0_index + H * x0), _fp8_static_v(ob, sc1), m)
                    tl.store(OB2 + (r0_index + H * x0), _fp8_static_v(ob, sc2), m)
                else:
                    tl.store(OB + (r0_index + H * x0), ob, m)


# ----------------------------------------------------------------------------- launcher
def _aligned(t: torch.Tensor) -> torch.Tensor:
    """Contiguous and 16-byte aligned (Inductor's copy_if_misaligned contract)."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 16 != 0:
        t = t.clone()
    return t


def resid_fused(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    store: bool,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    eps_a: float,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    eps_b: float,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    nread: int,
    b_mode: int,
    r0_block: int,
    forget: float = 0.1,
    b_pat: int | None = None,
    impl: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(streams_or_token, out_a, out_b, out_b1, out_b2)`.

    `streams_or_token` is the new `[T, 3H]` FP32 streams when `store` and a
    0-element tensor otherwise (usable as an ordering token). Unused outputs are
    0-element tensors. `impl` forces a kernel ("loop", "smallt", "smallt_pdl");
    None picks by T (`pick_impl`).
    """
    assert x.dtype == torch.float32 and x.dim() == 2
    T, S = x.shape
    H = S // 3
    check_hidden_size(H)
    dev = x.device
    x = _aligned(x)
    empty_f32 = x.new_empty(0)
    empty_bf16 = x.new_empty(0, dtype=torch.bfloat16)
    empty_fp8 = x.new_empty(0, dtype=torch.float8_e4m3fn)
    out = torch.empty((T, S), dtype=torch.float32, device=dev) if store else empty_f32
    out_a = (
        torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        if nread >= 1
        else empty_bf16
    )
    if nread >= 2:
        if b_mode == B_FP8X3:
            out_b = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=dev)
            out_b1 = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=dev)
            out_b2 = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=dev)
        else:
            out_b = torch.empty(
                (T, H),
                dtype=torch.bfloat16 if b_mode == B_BF16 else torch.float32,
                device=dev,
            )
            out_b1 = empty_fp8
            out_b2 = x.new_empty(0, dtype=torch.float8_e4m3fn)
    else:
        out_b = x.new_empty(0, dtype=torch.bfloat16)
        out_b1 = empty_fp8
        out_b2 = x.new_empty(0, dtype=torch.float8_e4m3fn)
    if T == 0:
        return out, out_a, out_b, out_b1, out_b2

    assert u2 is None or u1 is not None
    _launch(
        x,
        u1,
        ret1,
        gain1,
        u2,
        ret2,
        gain2,
        out,
        store,
        la,
        na,
        out_a,
        eps_a,
        lb,
        nb,
        out_b,
        out_b1,
        out_b2,
        eps_b,
        sb0,
        sb1,
        sb2,
        nread,
        b_mode,
        r0_block,
        forget,
        default_bpat(nread, b_mode) if b_pat is None else b_pat,
        pick_impl(T) if impl is None else impl,
    )
    return out, out_a, out_b, out_b1, out_b2


def pick_impl(T: int) -> str:
    """Kernel for a launch with T rows. T is the padded batch size, so in a CUDA
    graph the choice is fixed per captured size."""
    if T <= SMALLT_MAX:
        return "smallt_pdl" if T <= SMALLT_PDL_MAX else "smallt"
    return "loop"


def _launch(
    x,
    u1,
    ret1,
    gain1,
    u2,
    ret2,
    gain2,
    out,
    store,
    la,
    na,
    out_a,
    eps_a,
    lb,
    nb,
    out_b,
    out_b1,
    out_b2,
    eps_b,
    sb0,
    sb1,
    sb2,
    nread,
    b_mode,
    r0_block,
    forget,
    b_pat,
    impl="loop",
):
    T, S = x.shape
    H = S // 3

    def p(t):
        return _aligned(t) if t is not None and t.numel() > 0 else x

    if impl in ("smallt", "smallt_pdl"):
        pdl = impl == "smallt_pdl"
        extra = {"launch_pdl": True} if pdl else {}
        _nemotron_shortcut_resid_smallt_kernel[(T,)](
            x,
            p(u1),
            p(u2),
            out if store else x,
            p(ret1),
            p(gain1),
            p(ret2),
            p(gain2),
            p(la),
            p(na),
            out_a if nread >= 1 else x,
            p(lb),
            p(nb),
            out_b if nread >= 2 else x,
            out_b1 if out_b1.numel() > 0 else x,
            out_b2 if out_b2.numel() > 0 else x,
            p(sb0),
            p(sb1),
            p(sb2),
            T,
            H=H,
            HF=float(H),
            EPS_A=float(eps_a),
            EPS_B=float(eps_b),
            FORGET=float(forget),
            HAS_U1=u1 is not None,
            HAS_U2=u2 is not None,
            STORE=bool(store),
            NREAD=int(nread),
            B_MODE=int(b_mode),
            B_PAT=int(b_pat),
            XBLOCK=1,
            R0_BLOCK=int(r0_block),
            USE_PDL=pdl,
            num_warps=8,
            num_stages=1,
            **extra,
        )
        return
    assert impl == "loop", impl
    _nemotron_shortcut_resid_kernel[(T,)](
        x,
        p(u1),
        p(u2),
        out if store else x,
        p(ret1),
        p(gain1),
        p(ret2),
        p(gain2),
        p(la),
        p(na),
        out_a if nread >= 1 else x,
        p(lb),
        p(nb),
        out_b if nread >= 2 else x,
        out_b1 if out_b1.numel() > 0 else x,
        out_b2 if out_b2.numel() > 0 else x,
        p(sb0),
        p(sb1),
        p(sb2),
        T,
        H=H,
        HF=float(H),
        EPS_A=float(eps_a),
        EPS_B=float(eps_b),
        FORGET=float(forget),
        HAS_U1=u1 is not None,
        HAS_U2=u2 is not None,
        STORE=bool(store),
        NREAD=int(nread),
        B_MODE=int(b_mode),
        B_PAT=int(b_pat),
        XBLOCK=1,
        R0_BLOCK=int(r0_block),
        num_warps=8,
        num_stages=1,
    )


# -------------------------------------------------------------------- custom op
def _op_impl(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    store: bool,
    nread: int,
    b_mode: int,
    eps_a: float,
    eps_b: float,
    forget: float,
    r0_block: int,
    b_pat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return resid_fused(
        x,
        u1,
        ret1,
        gain1,
        u2,
        ret2,
        gain2,
        store,
        la,
        na,
        eps_a,
        lb,
        nb,
        eps_b,
        sb0,
        sb1,
        sb2,
        nread,
        b_mode,
        r0_block,
        forget,
        b_pat,
    )


def _op_fake(
    x: torch.Tensor,
    u1: torch.Tensor | None,
    ret1: torch.Tensor | None,
    gain1: torch.Tensor | None,
    u2: torch.Tensor | None,
    ret2: torch.Tensor | None,
    gain2: torch.Tensor | None,
    la: torch.Tensor | None,
    na: torch.Tensor | None,
    lb: torch.Tensor | None,
    nb: torch.Tensor | None,
    sb0: torch.Tensor | None,
    sb1: torch.Tensor | None,
    sb2: torch.Tensor | None,
    store: bool,
    nread: int,
    b_mode: int,
    eps_a: float,
    eps_b: float,
    forget: float,
    r0_block: int,
    b_pat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, S = x.shape
    H = S // 3
    out = x.new_empty((T, S)) if store else x.new_empty(0)
    out_a = x.new_empty((T, H) if nread >= 1 else (0,), dtype=torch.bfloat16)
    if nread >= 2:
        dt = {B_BF16: torch.bfloat16, B_FP8X3: torch.float8_e4m3fn}.get(
            b_mode, torch.float32
        )
        out_b = x.new_empty((T, H), dtype=dt)
        n12 = (T, H) if b_mode == B_FP8X3 else (0,)
        out_b1 = x.new_empty(n12, dtype=torch.float8_e4m3fn)
        out_b2 = x.new_empty(n12, dtype=torch.float8_e4m3fn)
    else:
        out_b = x.new_empty(0, dtype=torch.bfloat16)
        out_b1 = x.new_empty(0, dtype=torch.float8_e4m3fn)
        out_b2 = x.new_empty(0, dtype=torch.float8_e4m3fn)
    return out, out_a, out_b, out_b1, out_b2


_OPS_REGISTERED = False


def register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="nemotron_shortcut_resid_fused",
        op_func=_op_impl,
        mutates_args=[],
        fake_impl=_op_fake,
    )
    _OPS_REGISTERED = True


# ------------------------------------------------------------------- model glue
# Duck-typed on model.py's layer classes (no import cycle):
#   shortcut-MoE block: .shortcut_read, .moe, .mixer_residual_connection,
#   .mixer_projections / .mix (the mixer split at its attention or GDP op), ...
#   simple block (GDP / MLP / attention): .residual_connection + .mixer|.mlp|.self_attn


def _is_shortcut(layer) -> bool:
    return hasattr(layer, "shortcut_read") and hasattr(layer, "moe")


def _fp8_prequant_ok(layer) -> bool:
    """True if the SDSA mixer's three static-FP8 input linears accept a
    pre-quantized FP8 activation (QuantizedActivation with kFp8StaticTensorSym,
    the capability ModelOptLinearMethod exposes via expose_input_quant_key).
    Evaluated once at model init (outside tracing)."""
    import vllm.envs as envs
    from vllm.model_executor.layers.fusion.quant_activation import (
        get_input_quant_key,
    )

    if envs.VLLM_BATCH_INVARIANT:
        return False
    attn = getattr(layer, "self_attn", None)
    indexer = getattr(attn, "indexer", None)
    if attn is None or indexer is None:
        return False
    for lin in (attn.qkv_proj, indexer["q_proj"], indexer["k_proj"]):
        if get_input_quant_key(lin) != _kFp8StaticTensorSym:
            return False
        qm = getattr(lin, "quant_method", None)
        kernel = getattr(qm, "kernel", None) or getattr(qm, "fp8_linear", None)
        names = list(getattr(kernel, "layer_param_names", None) or [])
        # The GEMM must take its activation scale from layer.input_scale (the
        # same tensor the fused quant divides by).
        if len(names) < 3 or names[2] != "input_scale":
            return False
        if getattr(lin, "bias", None) is not None:
            return False
    return True


def _fp8_linears(layer):
    attn = layer.self_attn
    return (attn.qkv_proj, attn.indexer["q_proj"], attn.indexer["k_proj"])


class _Spec(NamedTuple):
    """What the fused op computes for the block that follows (a NamedTuple so
    Dynamo traces it as a constant)."""

    kind: str
    nread: int = 0
    la: Any = None
    na: Any = None
    eps_a: float = 1e-5
    lb: Any = None
    nb: Any = None
    eps_b: float = 1e-5
    b_mode: int = B_BF16
    scales: tuple = (None, None, None)
    r0: int = R0_DEFAULT


def _next_spec(model, nxt) -> _Spec:
    if nxt is None:  # final readout + norm
        norm = model.norm
        return _Spec(
            "final", 1, model.residual_readout.logit, norm.weight, norm.variance_epsilon
        )
    if _is_shortcut(nxt):
        sn = nxt.shortcut_input_layernorm
        mn = nxt.input_layernorm
        la, lb = nxt.shortcut_read.logit, nxt.mixer_residual_connection.read_logit
        if getattr(nxt, "_resid_fp8_prequant", False):
            return _Spec(
                "shortcut",
                2,
                la,
                sn.weight,
                sn.variance_epsilon,
                lb,
                mn.weight,
                mn.variance_epsilon,
                B_FP8X3,
                tuple(lin.input_scale for lin in _fp8_linears(nxt)),
                R0_FP8,
            )
        if getattr(nxt, "self_attn", None) is not None:
            # FP8-input attention we cannot pre-quantize: let the original module
            # read (Inductor fuses its FP8 quant from the FP32 norm output).
            return _Spec("shortcut", 1, la, sn.weight, sn.variance_epsilon)
        return _Spec(
            "shortcut",
            2,
            la,
            sn.weight,
            sn.variance_epsilon,
            lb,
            mn.weight,
            mn.variance_epsilon,
            B_BF16,
        )
    n = nxt.input_layernorm
    return _Spec(
        "simple", 1, nxt.residual_connection.read_logit, n.weight, n.variance_epsilon
    )


def _fused(streams, u1, conn1, u2, conn2, store, spec: _Spec):
    scales = spec.scales
    return torch.ops.vllm.nemotron_shortcut_resid_fused(
        streams,
        u1,
        conn1.retention_logit,
        conn1.write_logit,
        u2,
        conn2.retention_logit if conn2 is not None else None,
        conn2.write_logit if conn2 is not None else None,
        spec.la,
        spec.na,
        spec.lb,
        spec.nb,
        scales[0],
        scales[1],
        scales[2],
        store,
        spec.nread,
        spec.b_mode,
        float(spec.eps_a),
        float(spec.eps_b),
        float(conn1.retention_max_forget),
        int(spec.r0),
        default_bpat(spec.nread, spec.b_mode),
    )


def _pre_from(spec: _Spec, out_a, out_b, out_b1, out_b2):
    if spec.kind != "shortcut":
        return (out_a, None)
    if spec.nread < 2:
        return (out_a, None)
    if spec.b_mode == B_FP8X3:
        return (out_a, (out_b, out_b1, out_b2))
    return (out_a, out_b)


def _orig_pre(layer, streams):
    if _is_shortcut(layer):
        return (None, None)
    return (None,)


def _sdsa_prequant_projections(layer, q):
    """NemotronShortcutSparseAttention.project with pre-quantized FP8 inputs:
    (qkv, indexer_q, indexer_k), as forward_projected takes them."""
    # Only reached after _fp8_prequant_ok, which needs the model glue imported.
    outs = []
    for lin, data in zip(_fp8_linears(layer), q):
        qa = _QuantizedActivation(
            data=data,
            scale=lin.input_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=data.shape,
            quant_key=_kFp8StaticTensorSym,
        )
        outs.append(lin(qa)[0])
    return tuple(outs)


def _layer_fast(layer, streams, pre, spec: _Spec, store: bool):
    if _is_shortcut(layer):
        routed, mixer_in = pre
        if routed is None:
            norm = layer.shortcut_input_layernorm
            routed = norm(layer.shortcut_read(streams).to(norm.weight.dtype))
        if mixer_in is None:
            mixer_in = layer.mixer_residual_connection.read(
                streams, layer.input_layernorm
            )
        dispatch = layer.moe.begin_staged(routed)
        if isinstance(mixer_in, tuple):
            projections = _sdsa_prequant_projections(layer, mixer_in)
        else:
            projections = layer.mixer_projections(mixer_in)
        # As ShortcutMoELayer.forward: the attention or GDP op ends a piecewise
        # CUDA graph piece, which must not end with the dispatch in flight.
        dispatch = layer.moe.receive_staged(dispatch, projections)
        mixer_out = layer.mix(*projections)
        mconn, econn = layer.mixer_residual_connection, layer.moe_residual_connection
        pre_moe = layer.pre_moe_layernorm
        moe_spec = _Spec(
            "simple", 1, econn.read_logit, pre_moe.weight, pre_moe.variance_epsilon
        )
        # Mixer write + MoE read without materializing the mixer-written streams;
        # the 0-element first output is the ordering token for the routed experts.
        token, shared_in, _, _, _ = _fused(
            streams, mixer_out, mconn, None, None, False, moe_spec
        )
        combine = layer.moe.run_staged_experts(dispatch, token)
        moe_out = layer.moe.finish_staged(combine, shared_in)
        if layer.shortcut_post_norm is not None:
            moe_out = layer.shortcut_post_norm(moe_out)
        new, a, b, b1, b2 = _fused(
            streams, mixer_out, mconn, moe_out, econn, store, spec
        )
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
        new, a, b, b1, b2 = _fused(
            streams, u, layer.residual_connection, None, None, store, spec
        )
    return new, _pre_from(spec, a, b, b1, b2)


def _configure_weight_offload() -> bool:
    """The fused loop bypasses the offloader's per-layer forward wrappers."""
    from vllm.model_executor.offloader import (
        NoopOffloader,
        PrefetchOffloader,
        UVAOffloader,
        get_offloader,
    )
    from vllm.model_executor.offloader.prefetch import _get_next_prefetch_index

    offloader = get_offloader()
    if isinstance(offloader, NoopOffloader):
        return True
    if isinstance(offloader, UVAOffloader):
        # The embedding lookup finishes before the loop. An empty selector
        # can also offload decoder weights.
        return (
            offloader.uva_offloading
            and bool(offloader.cpu_offload_params)
            and offloader.cpu_offload_params <= {"embed_tokens", "embed_tokens.weight"}
        )
    # The preceding layer already reads the next layer's norms and scales.
    # Only the routed matrices can safely wait until their own layer.
    if not (
        isinstance(offloader, PrefetchOffloader)
        and offloader.offload_params
        and offloader.offload_params <= {"w13_weight", "w2_weight"}
    ):
        return False

    selected = offloader.module_offloaders
    if not all(_is_shortcut(entry.module) for entry in selected):
        return False
    for i, entry in enumerate(selected):
        target = _get_next_prefetch_index(i, offloader.prefetch_step, len(selected))
        entry.module._expert_prefetch = (i, target)
    return True


def model_supported(model, vllm_config) -> str | None:
    """None if the fast path applies to this NemotronShortcutTextModel, else
    the reason."""
    from vllm.distributed import get_pp_group

    cfg = model.config
    if get_pp_group().world_size != 1:
        return "pipeline parallel"
    if not getattr(cfg, "residual_in_fp32", False):
        return "residual_in_fp32 is off"
    # The kernels write BF16 reads and index the FP32 streams with 32-bit offsets.
    if vllm_config.model_config.dtype != torch.bfloat16:
        return "model dtype is not bfloat16"
    if cfg.hidden_size < MIN_HIDDEN_SIZE:
        return f"hidden_size {cfg.hidden_size} < {MIN_HIDDEN_SIZE}"
    max_t = vllm_config.scheduler_config.max_num_batched_tokens
    if max_t * 3 * cfg.hidden_size >= 2**31:
        return f"max_num_batched_tokens {max_t} exceeds 32-bit stream offsets"
    if getattr(cfg, "wide_residual_num_streams", 0) != 3:
        return "wide_residual_num_streams != 3"
    for layer in model.layers:
        conns = (
            (layer.mixer_residual_connection, layer.moe_residual_connection)
            if _is_shortcut(layer)
            else (getattr(layer, "residual_connection", None),)
        )
        for c in conns:
            if c is None or getattr(c, "retention_logit", None) is None:
                return f"{type(layer).__name__} has no learned-retention wide residual"
    if not _configure_weight_offload():
        return "CPU weight prefetch is active"
    for layer in model.layers:
        # Piecewise shortcut-MoE (DP > 1) mixers read BF16 hidden states
        # (mix_piecewise runs the input projections itself): no FP8 prequant.
        layer._resid_fp8_prequant = (
            _is_shortcut(layer)
            and not getattr(layer, "piecewise_scmoe", False)
            and _fp8_prequant_ok(layer)
        )
    return None


def forward_backbone(
    model,
    streams: torch.Tensor,
    aux_hidden_states: list[torch.Tensor],
    next_spec=_next_spec,
    run_layer=_layer_fast,
) -> torch.Tensor:
    """All blocks of `model` (a NemotronShortcutTextModel) plus the final
    readout norm."""
    layers = list(model.layers)
    pre = _orig_pre(layers[0], streams)
    for i, layer in enumerate(layers):
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        spec = next_spec(model, nxt)
        capture = i + 1 in model.aux_hidden_state_layers
        prefetch = getattr(layer, "_expert_prefetch", None)
        if prefetch is not None:
            torch.ops.vllm.wait_prefetch(streams, prefetch[0])
        streams, pre = run_layer(
            layer, streams, pre, spec, store=nxt is not None or capture
        )
        if prefetch is not None:
            output = streams if nxt is not None else pre[0]
            torch.ops.vllm.start_prefetch(output, prefetch[1])
        if capture:
            aux_hidden_states.append(model._read_aux_hidden(streams))
    return pre[0]
