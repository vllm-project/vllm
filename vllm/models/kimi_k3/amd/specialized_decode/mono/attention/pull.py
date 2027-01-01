# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (C) 2024-2026, Advanced Micro Devices, Inc.
"""Stage one TP8 pull tile while the first wave converts Q.

Waves 4..7 each own 32 consecutive tokens and all four latent column
blocks. Every index is read and folded once. They write the same latent
LDS permutation used by the multi-tile body, plus the scale, RoPE and
mask inputs. Waves 0..3 consume it after the first tile barrier.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.tensor_shim import GTensor, buf_base_i64
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.models.kimi_k3.amd.ops.flydsl_sparse_mla_gfx950 import (
    _L,
    _P_OFF,
    _V_OFF,
    RECORD_BYTES,
    _BoundedI32,
    _global_i32,
    _global_llvm_ptr,
    _lds_llvm_ptr,
    _lds_load,
    _lds_store,
    _q_prologue_load,
    _q_prologue_quant,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.dsa_fold import (
    BS_BITS,
    BS_POS,
    LG_POS,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    lane_gather,
    ld_i32,
    load_ptr64,
    traced,
    uniform,
)

# Past the original P buffer (4 waves, 16 token groups, 12 heads).
# KV side records and a single copy of the 64 lanes of packed Q.
_SIDE = _P_OFF + 4 * 16 * 12 * 16
_ROPE = _SIDE + 128 * 16
_SLOT = _ROPE + 128 * 128
_HI = _SLOT + 128 * 4
_LO = _HI + 4 * 64 * 32
_QR = _LO + 4 * 64 * 32
_QS = _QR + 2 * 64 * 16
LDS_BYTES = _QS + 64 * 8


def _word(address):
    # Global AS, 32-bit aligned, relaxed atomic at default LLVM system scope.
    return fx.Int32(
        llvm.load(
            T.i32,
            _global_llvm_ptr(address),
            alignment=4,
            ordering=llvm.AtomicOrdering.monotonic,
        )
    )


@traced
def _poll(address, tag):
    word = _word(address)
    retries = fx.Int32(0)
    while (((word >> 21) & 2047) != tag) & (retries < (1 << 23)):
        rocdl.s_sleep(1)
        word = _word(address)
        retries = retries + 1
    if ((word >> 21) & 2047) != tag:
        llvm.intr_trap()
    return (word << 11) >> 11


@traced
def stage_kv(c, v, barriers):
    """Pull one quarter of the slice per producer wave, including padding."""
    a = c["args"]
    tid = fx.Int32(c["tid"])
    w, lane = uniform(tid // 64) - 4, tid % 64
    qi, sj = fx.Int32(v) // 16, fx.Int32(v) % 16
    base = uniform(fx.ptrtoint(c["lds"]))
    kv_base = buf_base_i64(a["kv"])
    ip = GTensor(a["iptr"], dtype=T.i32, shape=(-1,))
    ip_hi, ip_lo = ip[qi + 1], ip[qi]
    metadata = a["topk"]
    peer = load_ptr64(metadata, qi)
    if const_expr("inline_tag" in a):
        tag = a["inline_tag"]
    else:
        tag = uniform(ld_i32(metadata, fx.Int32(16)))
    col = sj * 128 + w * 32 + lane
    row_len = uniform(ip_hi) - uniform(ip_lo)
    bsm = fx.Int64(a["bsm"])
    mag = bsm & ((1 << BS_POS) - 1)
    bs = fx.Int32(bsm >> BS_POS) & ((1 << BS_BITS) - 1)
    bs_sh = (bsm >> LG_POS) + 31
    nblk = fx.Int32(a["idx_bytes"]) // 4
    bt = _BoundedI32(a["bt"], a["idx_bytes"])
    slot = fx.Int32(0)
    if lane < 32:
        tok = _poll(peer + fx.Int64((tag & 1) * 2048 + col) * 4, tag)
        # Match the converter. An invalid entry within the row uses
        # physical slot zero. Positions beyond the row are masked.
        blk = fx.Int32((fx.Int64(tok) * mag) >> bs_sh)
        ok = (tok >= 0) & (blk < nblk)
        b = fx.Int32(bt[ok.select(blk, fx.Int32(0))])
        phys = ok.select(b * fx.Int32(a["bsr"]) + (tok - blk * bs), fx.Int32(0))
        slot = (col < row_len).select(phys, fx.Int32(-1))
        _lds_store(
            Vec.from_elements([slot], fx.Int32),
            T.i32,
            base + _SLOT + (w * 32 + lane) * 4,
            4,
        )

    # The four column blocks use the same shuffle of eight records.
    safe = (slot >= 0).select(slot, fx.Int32(0))
    ix = [lane_gather(safe, lane // 8 + 8 * j) for j in range(4)]
    qix = [lane_gather(safe, (lane & 15) + 16 * s) for s in range(2)]
    g = lane // 16
    side = []
    for s in range_constexpr(2):
        row = kv_base + fx.Int64(qix[s]) * RECORD_BYTES
        scale = _global_i32(row + fx.Int64(_L + g * 4), 1)
        side.append(Vec.from_elements([scale], fx.Int32))
        for i in range_constexpr(2):
            side.append(_global_i32(row + fx.Int64(_L + 16 + 64 * i + g * 16), 4))
    for j in range_constexpr(4):
        sw = (lane % 8) ^ (4 * (j & 1) + lane // 16) ^ (2 * ((j >> 1) & 1))
        row = kv_base + fx.Int64(ix[j]) * RECORD_BYTES + fx.Int64(sw * 16)
        for block in range_constexpr(4):
            src = _global_llvm_ptr(row + fx.Int64(block * 128))
            dst = _lds_llvm_ptr(base + _V_OFF + block * 16384 + w * 4096 + j * 1024)
            rocdl.global_load_lds(src, dst, 16, 0)
    for s in range_constexpr(2):
        idx = w * 32 + 16 * s + (lane & 15) + 128 * g
        _lds_store(side[3 * s], T.i32, base + _SIDE + idx * 4, 4)
        for i in range_constexpr(2):
            off = base + _ROPE + (i * 512 + idx) * 16
            _lds_store(side[3 * s + 1 + i], T.i32, off, 16)

    # All records must be visible before the first QK read. Use bare
    # barriers as in _shadow so consecutive barriers cannot coalesce.
    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    for _ in range_constexpr(barriers):
        rocdl.s_barrier()


@traced
def stage_q(c, w, lane, q_row, h_ok):
    """Convert Q once per CTA and publish it at the existing tile barrier."""
    if w == 0:
        base = uniform(fx.ptrtoint(c["lds"]))
        g = lane // 16
        q = GTensor(c["args"]["q"], dtype=T.i32, shape=(-1,))
        raw = _q_prologue_load(q, q_row, g)
        rope = [
            Vec(q.load(q_row + (_L + 32 * i) // 2 + g * 4, vec_size=4))
            for i in range_constexpr(2)
        ]
        hi, sc, lo, scl = _q_prologue_quant(raw, g, h_ok)
        for j in range_constexpr(4):
            off = base + (j * 64 + lane) * 32
            _lds_store(hi[j], T.i32, off + _HI, 16)
            _lds_store(lo[j], T.i32, off + _LO, 16)
        for j in range_constexpr(2):
            _lds_store(rope[j], T.i32, base + _QR + (j * 64 + lane) * 16, 16)
        scales = Vec.from_elements([sc, scl], fx.Int32)
        _lds_store(scales, T.i32, base + _QS + lane * 8, 8)


def read_q(base, lane):
    hi = [_lds_load(T.i32, 8, base + _HI + (j * 64 + lane) * 32, 16) for j in range(4)]
    lo = [_lds_load(T.i32, 8, base + _LO + (j * 64 + lane) * 32, 16) for j in range(4)]
    qr = [_lds_load(T.i32, 4, base + _QR + (j * 64 + lane) * 16, 16) for j in range(2)]
    sc = _lds_load(T.i32, 2, base + _QS + lane * 8, 8)
    return hi, fx.Int32(sc[0]), lo, fx.Int32(sc[1]), qr


def read_side(base, w, t, g):
    side, slots = [], []
    for s in range(2):
        tok = w * 32 + 16 * s + t
        idx = tok + 128 * g
        side.append(_lds_load(T.i32, 1, base + _SIDE + idx * 4, 4))
        for i in range(2):
            off = base + _ROPE + (i * 512 + idx) * 16
            side.append(_lds_load(T.i32, 4, off, 16))
        slots.append(fx.Int32(_lds_load(T.i32, 1, base + _SLOT + tok * 4, 4)[0]))
    return side, slots
