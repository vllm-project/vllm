# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501

# Vendored from AMD's Muse Spark FlyDSL monokernel kernels (mk/dev.py):
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Device-side primitives of the Muse Spark monokernel.

Adapted from ATOM's `atom/mono/device` (ops.py, sync.py; MIT, AMD). Differences
from ATOM that matter:

* Mailbox tags are epoch based (`tag = epoch * 64 + slot + 1` with the epoch a
  device word bumped once per forward inside the CUDA graph) instead of ATOM's
  zero-at-step-start discipline: nothing is ever zeroed.
* Every spin is bounded by a wall-clock timeout (s_memrealtime, 100 MHz) that
  writes a diagnostic record and sets a sticky FAILED word, so a bug turns into
  a report instead of a hang.
"""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

BLOCKS = 256
THREADS = 512
WAVES = THREADS // 64

# gfx950 cache-policy bits (LLVM CPol): SC0 = 1, SC1 = 16, NT = 2.
CM_DEV = 16  # device scope: past the per-XCD L2
CM_SYS = 17  # system scope
CM_NT = 2  # nontemporal: weights streamed once


def traced(fn):
    """FlyDSL AST rewriting for a helper (`if` / `while` on traced values)."""
    return ASTRewriter.transform(fn)


def rsrc(addr, nbytes=None):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def memrealtime():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def readlane(v, src_lane):
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    r = fx.Int32(rocdl.readlane(T.i32, bits, fx.Int32(src_lane)))
    return r.bitcast(fx.Float32) if isinstance(v, fx.Float32) else r


def fresh(v):
    """An opaque v_mov: stops LLVM hoisting / CSE of lane math into long-lived
    registers (ATOM ops.fresh)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [fx.Int32(v).ir_value()], "v_mov_b32 $0, $1", "=v,v",
            has_side_effects=True
        )
    )  # fmt: skip


def _hw_f32(name, x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(x).ir_value()], [], [])
    )


def hw_rsq(x):
    return _hw_f32("llvm.amdgcn.rsq.f32", x)


def hw_exp2(x):
    return _hw_f32("llvm.amdgcn.exp2.f32", x)


def hw_sqrt(x):
    return _hw_f32("llvm.amdgcn.sqrt.f32", x)


def permlane_swap(off, x, y):
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    pr = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(fx.Int32(x)),
        as_ir_value(fx.Int32(y)),
        False,
        False,
    )
    return tuple(fx.Int32(llvm.extractvalue(T.i32, pr, [j])) for j in range(2))


def xshfl(v, off):
    assert off in (1, 2, 4, 8, 16, 32), off
    if off >= 16:
        return v.shuffle_xor(off, 64)
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x118, 0xF, 0xC, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x108, 0xF, 0x3, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32) if is_f else y


def xred(v, off, op):
    if off < 16:
        return op(v, xshfl(v, off))
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    a, b = permlane_swap(off, x, x)
    if is_f:
        return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    return op(type(v)(a), type(v)(b))


def _add(a, b):
    return a + b


def butterfly(v, offsets, op=_add):
    for off in offsets:
        v = xred(v, off, op)
    return v


def wave_sum(v):
    return butterfly(v, (32, 16, 8, 4, 2, 1))


def wave_max_i32(v):
    """The wave max on every lane: row max by DPP (quad_perm, row_ror), then the
    16 / 32 lane swaps. Needs all 64 lanes active (bound_ctrl reads 0 from an
    inactive lane)."""
    for ctrl in (0xB1, 0x4E, 0x124, 0x128):
        v = fx.max(v, fx.Int32(update_dpp_i32(v, v, ctrl, 0xF, 0xF, True)))
    return butterfly(v, (16, 32), fx.max)


def reduce_scatter_all(vals, n, lane):
    """S = n per-lane partials (n a power of two) -> the n wave sums, in `wave_sum`'s
    pairing order per value (bitwise). Each split stage swaps one value pair per token
    pair (`permlane_swap` at off >= 16, else 2 selects + one `xshfl`); the offsets below
    64 / n finish as a butterfly. Returns (the sum, this lane's token, whether this lane
    is its token's lowest lane)."""
    m = n
    off = 32
    while m > 1:
        half = m // 2
        if off >= 16:
            for j in range(half):
                # the lo lane gets (own x, hi partner's x), the hi lane (lo partner's
                # y, own y): every lane sums (lo-lane value, hi-lane value)
                a, b = permlane_swap(
                    off, vals[j].bitcast(fx.Int32), vals[j + half].bitcast(fx.Int32)
                )
                vals[j] = a.bitcast(fx.Float32) + b.bitcast(fx.Float32)
        else:
            bit = (lane & off) != 0
            for j in range(half):
                send = bit.select(vals[j], vals[j + half])
                keep = bit.select(vals[j + half], vals[j])
                vals[j] = keep + xshfl(send, off)
        vals = vals[:half]
        m = half
        off //= 2
    v = vals[0]
    grp = 64 // n
    for o in (4, 2, 1):
        if o < grp:
            v = xred(v, o, _add)
    sh = grp.bit_length() - 1
    return v, (lane >> sh) & (n - 1), (lane & (grp - 1)) == 0


def ballot(pred):
    return fx.Int64(rocdl.ballot(T.i64, as_ir_value(pred)))


def popcount(x):
    return fx.Int32(fx.ctpop(x))


def lanes_below(bal, lane):
    return popcount(bal & ((fx.Int64(1) << fx.Int64(lane)) - 1))


def _xpartner(v, off, lane):
    if off < 16:
        return xshfl(v, off)
    a, b = permlane_swap(off, v, v)
    return ((lane & off) != 0).select(a, b)


def wave_incl_scan(v, lane):
    blk = v
    for off in (1, 2, 4, 8, 16, 32):
        o = _xpartner(blk, off, lane)
        v = v + ((lane & off) != 0).select(o, 0)
        blk = blk + o
    return v


def bpermute(v, src_lane):
    """Lane `src_lane`'s i32 v (ds_bpermute: the LDS crossbar, no LDS memory)."""
    return fx.Int32(
        rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v).ir_value())
    )


def mfma_bf16(a, b, c):
    """16x16x32 bf16 MFMA: a, b bf16x8 vectors, c f32x4."""
    return fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))


def bf16_round(a):
    return fx.Float32(fx.Float32(a).to(fx.BFloat16))


def bf16_pair(a, b):
    """Two f32 -> one i32 word holding (bf16(a) low, bf16(b) high), RNE."""
    return (
        fx.Vector.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


E4M3_MAX = 448.0


def e4m3_dword(a, b, inv):
    """VLLM's fp8 KV insert of a lane's pair: bf16(a), bf16(b) times `inv`,
    saturated to +-448, RNE to e4m3. Lane 2i returns the dword of lanes 2i and
    2i + 1 (4 bytes in lane order); odd lanes return garbage. Both lanes of a
    pair must be active."""
    top = fx.Float32(E4M3_MAX)

    def sat(x):
        return as_ir_value(fx.Float32(fx.max(fx.min(bf16_round(x) * inv, top), -top)))

    pair = fx.Int32(
        rocdl.cvt_pk_fp8_f32(T.i32, sat(a), sat(b), as_ir_value(fx.Int32(0)), False)
    )
    lo = pair & fx.Int32(0xFFFF)
    return lo | (xshfl(lo, 1) << 16)


def e4m3x4_bf16(w):
    """One dword of 4 e4m3 (low byte first) -> 2 bf16 pair words (exact)."""
    out = []
    for hi in (False, True):
        f = fx.Vector(
            rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), as_ir_value(fx.Int32(w)), hi)
        )
        out.append(bf16_pair(f[0], f[1]))
    return out


def inv_kv_scale(ptr):
    """`1 / *ptr` (fp32, wave-uniform): the stock insert's `1.0f / *k_scale`."""
    return fx.Float32(1.0) / uniform(ld_i32(ptr, 0)).bitcast(fx.Float32)


def bf_lo(w):
    return (w << 16).bitcast(fx.Float32)


def bf_hi(w):
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def o_ss(xv):
    """The fp32 sum of squares of the bf16 pairs xv, in order (one gated o-norm lane)."""
    ss = fx.Float32(0.0)
    for w in xv:
        ss = ss + bf_lo(w) * bf_lo(w) + bf_hi(w) * bf_hi(w)
    return ss


def o_apply(xv, gv, ss, hd, eps):
    """bf16(x rms(x) sigmoid(g)) of the bf16 pairs xv / gv; ss = the head's sum of
    squares over its hd values."""
    rstd = fx.Float32(1.0) / hw_sqrt(ss * fx.Float32(1.0 / hd) + fx.Float32(eps))

    def sig(x):
        return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(x * fx.Float32(-LOG2E)))

    return [
        bf16_pair(bf_lo(x) * rstd * sig(bf_lo(g)), bf_hi(x) * rstd * sig(bf_hi(g)))
        for x, g in zip(xv, gv)
    ]


def fp4x8_bf16(word, scale_f32):
    """One dword of 8 E2M1 (low nibble first) times `scale_f32` -> bf16x8
    (exact: v_cvt_scalef32_pk_bf16_fp4, the aiter Muse a16w4 decode)."""
    parts = []
    for sel in range_constexpr(4):
        pair = rocdl.cvt_scalef32_pk_bf16_fp4(
            T.vec(2, T.bf16), as_ir_value(fx.Int32(word)), as_ir_value(scale_f32), sel
        )
        parts.append(fx.Vector(pair).bitcast(fx.Int32)[0])
    return fx.Vector.from_elements(parts, fx.Int32).bitcast(fx.BFloat16)


def e8m0_f32(code):
    """E8M0 biased exponent (an i32 holding 1..254) -> the f32 power of two."""
    return (fx.Int32(code) << 23).bitcast(fx.Float32)


def ld_i32(ptr, i, cm=0):
    return fx.Int32(
        bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32, cache_modifier=cm)
    )


def ld_f32(ptr, i, cm=0):
    return fx.Float32(
        bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.f32, cache_modifier=cm)
    )


def ld_vec(ptr, i, words, cm=0, nbytes=None):
    return fx.Vector(
        bo.buffer_load(
            rsrc(ptr, nbytes), i, vec_width=words, dtype=T.i32, cache_modifier=cm
        )
    )


OOB_DW = 0x3FFFFFFF  # a dword index past any buffer's num_records: the load returns 0, no memory access
OOB_BOUND = 0x80000000  # num_records of a mailbox resource: every real offset is below it, OOB_DW*4 above


def ld_vec_if(ok, ptr, i, words, nbytes, cm=0):
    """`words` dwords at dword `i`, or zeros without a memory access when not `ok`
    (out-of-range buffer offset; `nbytes` must bound the buffer)."""
    return fx.Vector(
        bo.buffer_load(
            rsrc(ptr, nbytes),
            ok.select(i, fx.Int32(OOB_DW)),
            vec_width=words,
            dtype=T.i32,
            cache_modifier=cm,
        )
    )


def ld_i32_if(ok, ptr, i, nbytes, cm=0):
    return fx.Int32(
        bo.buffer_load(
            rsrc(ptr, nbytes),
            ok.select(i, fx.Int32(OOB_DW)),
            vec_width=1,
            dtype=T.i32,
            cache_modifier=cm,
        )
    )


# ------------------------------------------------------------------ mailbox
DIAG_WORDS = 8
TIMEOUT_TICKS = 2 * 100_000_000  # 2 s at 100 MHz


@traced
def spin_bounded(
    load_all, pending, health, region_id, index, tag, v0=None, sleep=1, tag_at=1
):
    """Re-load until `pending` clears or TIMEOUT_TICKS pass; on a timeout the
    CTA's first record goes to `health` (word 0 = sticky FAILED, words
    8 + 8 bid .. = record) and later waits of this launch exit at once.
    `v0`: words already loaded (mb_issue), checked before the first re-load. `sleep`:
    s_sleep between re-loads. `tag_at`: the word of `load_all` that holds the first tag
    (the record keeps the tag it found there)."""
    t0 = memrealtime()
    v = load_all() if v0 is None else v0
    late = fx.Int32(0)
    failed = ld_i32(health, 0, CM_DEV)
    while pending(v) & (late == 0) & (failed == 0):
        rocdl.s_sleep(sleep)
        v = load_all()
        late = (memrealtime() - t0 > TIMEOUT_TICKS).select(fx.Int32(1), fx.Int32(0))
    if late != 0:
        bid = fx.block_idx.x
        at = fx.Int32(memrealtime() & 0x7FFFFFFF)
        record = [1, region_id, index, tag, v[tag_at], bid, at, 0]
        for h in range_constexpr(2):
            bo.buffer_store(
                fx.Vector.from_elements(
                    [fx.Int32(w) for w in record[4 * h : 4 * h + 4]], fx.Int32
                ),
                rsrc(health),
                DIAG_WORDS + bid * DIAG_WORDS + 4 * h,
                cache_modifier=CM_DEV,
            )
        bo.buffer_store(fx.Int32(1), rsrc(health), 0, cache_modifier=CM_DEV)
    return v


# Mailbox helpers are plain functions, not methods: FlyDSL's region
# analyzer carries every local whose method is called inside an ``if`` / ``while``
# as scf state, which an object of Python callables cannot be.
#
# ``tag`` is a traced Int32 (epoch-based, unique per launch and stage), so a pair
# from an earlier launch never matches; no region is ever zeroed.


def mb_put(tag, base, i, v, cm=CM_DEV):
    """Pair i := (v, tag), device scope (CM_SYS: system scope, a peer GPU's buffer)."""
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    bo.buffer_store(
        fx.Vector.from_elements([bits, tag], fx.Int32),
        rsrc(base),
        i * 2,
        cache_modifier=cm,
    )


def mb_put_sys(tag, base, i, v):
    mb_put(tag, base, i, v, CM_SYS)


def mb_put2(tag, base, i, w0, w1):
    """Pairs i, i+1 := (w0, tag), (w1, tag): one 16 B store (i even)."""
    bo.buffer_store(
        fx.Vector.from_elements([fx.Int32(w0), tag, fx.Int32(w1), tag], fx.Int32),
        rsrc(base),
        i * 2,
        cache_modifier=CM_DEV,
    )


def _mb_load(specs, oks, cm):
    """One load of every spec's pairs (see mb_poll)."""
    words = []
    for si, (b, i, n) in enumerate(specs):
        idx = fx.Int32(i) * 2
        if oks is not None:
            idx = oks[si].select(idx, fx.Int32(OOB_DW))
        w = fx.Vector(
            bo.buffer_load(
                rsrc(b, OOB_BOUND),
                idx,
                vec_width=2 * n,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        words += [w[e] for e in range(2 * n)]
    return fx.Vector.from_elements(words, fx.Int32)


def mb_issue(specs, oks=None, cm=CM_DEV):
    """Issue mb_poll's first load of `specs` (at most one batch) without
    waiting; pass the result to mb_poll(pre=...) with the same specs and
    `oks`, so the round trip overlaps the work issued in between."""
    assert len(specs) <= 16, len(specs)
    return _mb_load(specs, oks, cm)


def mb_poll(
    tag,
    health,
    specs,
    region_id=0,
    batch=16,
    oks=None,
    cm=CM_DEV,
    pre=None,
    sleep=1,
    expect=False,
):
    """[(base, pair index, npairs in {1, 2})] -> value words, all re-loaded
    together until every tag matches (one round trip after the last lands).
    `oks` (optional, one traced bool a spec): a false spec is not loaded (an
    out-of-range buffer offset, no memory access), returns zeros, and is not
    waited for. `pre`: the words of an earlier mb_issue of the same specs.
    `expect` (with `oks`): the out-of-range index and the expected
    tag (`tag`, or 0 for a false spec, whose load returns 0) are selected once
    before the spin, so no per-spec predicate stays live across it."""
    if len(specs) == 0:
        return []
    if len(specs) > batch:
        assert pre is None
        o1 = None if oks is None else oks[:batch]
        o2 = None if oks is None else oks[batch:]
        return mb_poll(
            tag,
            health,
            specs[:batch],
            region_id,
            batch,
            o1,
            cm,
            sleep=sleep,
            expect=expect,
        ) + mb_poll(
            tag,
            health,
            specs[batch:],
            region_id,
            batch,
            o2,
            cm,
            sleep=sleep,
            expect=expect,
        )

    exps, load_oks = None, oks
    if expect:
        assert oks is not None and pre is None
        assert len(oks) == len(specs)
        specs = [
            (b, fresh(ok.select(fx.Int32(i), fx.Int32(OOB_DW // 2))), n)
            for (b, i, n), ok in zip(specs, oks)
        ]
        exps = [fresh(ok.select(tag, fx.Int32(0))) for ok in oks]
        load_oks = None

    def pending(v):
        bad = None
        e = 0
        for si, (_, _, n) in enumerate(specs):
            for q in range(n):
                if exps is not None:
                    b1 = v[e + 2 * q + 1] != exps[si]
                else:
                    b1 = v[e + 2 * q + 1] != tag
                    if oks is not None:
                        b1 = b1 & oks[si]
                bad = b1 if bad is None else (bad | b1)
            e += 2 * n
        return bad

    v = spin_bounded(
        lambda: _mb_load(specs, load_oks, cm),
        pending,
        health,
        region_id,
        specs[0][1],
        tag,
        pre,
        sleep,
    )
    outs, e = [], 0
    for _, _, n in specs:
        outs.append([v[e + 2 * q] for q in range(n)])
        e += 2 * n
    return outs


def st_if(ok, v, base, i, cm=0):
    """buffer_store of v (i32 or i32 vector) at dword i, dropped (out-of-range offset, no
    branch) when not `ok`: keeps the waitcnt pass from draining at a join."""
    bo.buffer_store(
        v,
        rsrc(base, OOB_BOUND),
        ok.select(fx.Int32(i), fx.Int32(OOB_DW)),
        cache_modifier=cm,
    )


def mb_put_if(ok, tag, base, i, v, cm=CM_DEV):
    """Pair i := (v, tag) when `ok` (branch-free, see st_if)."""
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    st_if(ok, fx.Vector.from_elements([bits, tag], fx.Int32), base, fx.Int32(i) * 2, cm)
