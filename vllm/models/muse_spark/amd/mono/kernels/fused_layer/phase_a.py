# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: D403, E501
"""Constants and device helpers of phase A (router, pooler, routing)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.communication_ops_utils import _to_ptr_global
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.muse_spark.amd.mono.kernels.dev import (
    CM_DEV,
    _xpartner,
    memrealtime,
    readlane,
    xshfl,
)

GRID = 256
NW = 8
K = 8192
PH = 4096
E = 256
MMAX = 8
TOPK = 8
ROWS = PH // GRID  # 16 pooler rows a CTA
KW = K // NW  # 1024: K range of a wave
KC = 128  # K columns a chunk
CH = KW // KC  # 8 pooler chunks a wave
STEPS_C = KC // 32  # 4 MFMA steps a chunk
CPR = KC // 8  # 16-B slots a chunk row
IPC = 4  # 1-KB DMA instructions a 4-KB chunk
CHB = 4096  # bytes a chunk (pooler 16 x 128 bf16; router 1024 fp32)
HLT_WORDS = 8 + 8 * GRID
DBG_PTS = 16  # i64 slots a wave (32 i32)
SENT32 = -1  # 0xFFFFFFFF
PWW = 136  # reduce-scatter words a (tile, source): 16 x 8 pooler + 8 router
HROW = KW + 8  # LDS row (bf16) of the h slice: +16 B against bank conflicts


def _rs(addr, nbytes):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _dma(lds_p, vofs, rs, soff, nt=False):
    """16 B a lane, global (rs, vofs + soff) -> LDS lds_p + 16 lane (a 1-KB run a wave)."""
    llvm.InlineAsmOp(
        None,
        [lds_p, vofs.ir_value(), rs, soff.ir_value()],
        "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen"
        + (" nt" if nt else "")
        + " lds",
        "s,v,s,s",
        has_side_effects=True,
    )


def asm_ld4(rs, byte_off):
    """buffer_load_dwordx4 into VGPRs via inline asm: invisible to LLVM's waitcnt pass (which would otherwise count
    only the loads it knows and emit vmcnt(0), draining the inline-asm ring DMAs issued after them). The caller
    waits explicitly (_waitvm) and fences the scheduler (sched_barrier) before the first use."""
    vt = ir.VectorType.get([4], T.i32)
    return fx.Vector(
        llvm.inline_asm(
            vt,
            [fx.Int32(byte_off).ir_value(), rs],
            "buffer_load_dwordx4 $0, $1, $2, 0 offen",
            "=&v,v,s",
            has_side_effects=True,
        )
    )


def _waitvm(n):
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({n})", "", has_side_effects=True)


def raw_bar():
    llvm.InlineAsmOp(
        None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
    )
    rocdl.sched_barrier(0)


def wg_sync():
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    raw_bar()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def lgkm0():
    llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True)


def st_i64(addr_i64, w):
    fx.generic_store(
        _to_ptr_global(addr_i64, fx.Int64, 8),
        fx.Int64(w),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope="agent",
    )


def hw_exp(x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, "llvm.exp.f32", [fx.Float32(x).ir_value()], [], [])
    )


def bf2f(w, hi):
    """bf16 half of an i32 word as f32 (hi=False: low half)."""
    return (
        (w & fx.Int32(-65536)).bitcast(fx.Float32)
        if hi
        else (w << 16).bitcast(fx.Float32)
    )


def fmax64(a, b):
    return fx.Float64(
        llvm.call_intrinsic(
            T.f64,
            "llvm.maxnum.f64",
            [fx.Float64(a).ir_value(), fx.Float64(b).ir_value()],
            [],
            [],
        )
    )


def fma(a, b, c):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32,
            "llvm.fma.f32",
            [
                fx.Float32(a).ir_value(),
                fx.Float32(b).ir_value(),
                fx.Float32(c).ir_value(),
            ],
            [],
            [],
        )
    )


def health_rec(hlt_a, bid, cur, which):
    h_rs = _rs(hlt_a, HLT_WORDS * 4)
    at = fx.Int32(memrealtime() & 0x7FFFFFFF)
    rec = [
        fx.Int32(1),
        cur,
        fx.Int32(0),
        fx.Int32(bid),
        at,
        fx.Int32(which),
        fx.Int32(0),
        fx.Int32(0),
    ]
    for h in range_constexpr(2):
        bo.buffer_store(
            fx.Vector.from_elements(rec[4 * h : 4 * h + 4], fx.Int32),
            h_rs,
            fx.Int32(8 + 8 * fx.Int32(bid) + 4 * h),
            cache_modifier=CM_DEV,
        )
    bo.buffer_store(fx.Int32(1), h_rs, fx.Int32(0), cache_modifier=CM_DEV)


def ld_i64(addr_i64):
    return fx.Int64(
        fx.generic_load(
            _to_ptr_global(addr_i64, fx.Int64, 8),
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="agent",
        )
    )


def tword(val_f32, tag):
    return (fx.Int64(tag) << fx.Int64(32)) | (
        fx.Int64(fx.Float32(val_f32).bitcast(fx.Int32)) & fx.Int64(0xFFFFFFFF)
    )


def w_val(w):
    return fx.Int32(w).bitcast(fx.Float32)


def w_tag(w):
    return fx.Int32(w >> fx.Int64(32))


def xshfl64(d, off, lane):
    """partner (lane ^ off) value of an f64 (two 32-bit exchanges)."""
    w = fx.Float64(d).bitcast(fx.Int64)
    lo = fx.Int32(w)
    hi = fx.Int32(w >> fx.Int64(32))
    if off >= 16:
        lo2 = _xpartner(lo, off, lane)
        hi2 = _xpartner(hi, off, lane)
    else:
        lo2 = xshfl(lo, off)
        hi2 = xshfl(hi, off)
    return (
        (fx.Int64(hi2) << fx.Int64(32)) | (fx.Int64(lo2) & fx.Int64(0xFFFFFFFF))
    ).bitcast(fx.Float64)


def readlane64(d, src):
    w = fx.Float64(d).bitcast(fx.Int64)
    lo = readlane(fx.Int32(w), src)
    hi = readlane(fx.Int32(w >> fx.Int64(32)), src)
    return (
        (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
    ).bitcast(fx.Float64)


class A1Workspace:
    """Tagged statistics words `[32 rg][8 kr][8 t][8]` (128 KB), reduce-scatter words `[32 rg][8 src kr][136]`
    (0.28 MB), the (sum p^2, logit) parity table `[2][256][8]` (32 KB, all ones at init), epochs, health, stamps.
    Tag 0 never matches (LC + 1 >= 1 until the wrap test)."""

    def __init__(self, dev):
        import torch

        self.STW = torch.zeros(32 * 8 * MMAX * 8, dtype=torch.int64, device=dev)
        self.PWB = torch.zeros(32 * 8 * PWW, dtype=torch.int64, device=dev)
        self.TB = torch.full((2, GRID, MMAX), -1, dtype=torch.int64, device=dev)
        self.lc = torch.zeros(GRID, dtype=torch.int32, device=dev)
        self.hlt = torch.zeros(HLT_WORDS, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros(GRID * NW * DBG_PTS * 2, dtype=torch.int32, device=dev)
        props = torch.cuda.get_device_properties(dev)
        assert props.multi_processor_count >= GRID, (
            "needs 256 co-resident CTAs",
            props.multi_processor_count,
        )

    def nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (self.STW, self.PWB, self.TB, self.lc, self.hlt)
        )

    def health(self):
        h = self.hlt.cpu()
        recs = [
            h[8 + 8 * b : 16 + 8 * b].tolist() for b in range(GRID) if h[8 + 8 * b] != 0
        ]
        return int(h[0]), recs

    def clear_health(self):
        self.hlt.zero_()
