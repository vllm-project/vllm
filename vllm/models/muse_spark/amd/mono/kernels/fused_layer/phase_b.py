# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501
"""QKV GEMV tile map and device helpers of phase B."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import ptrtoint, range_constexpr, rocdl

from vllm.models.muse_spark.amd.mono.kernels.dev import CM_DEV, memrealtime, traced

from .ordering import poll_agent

N, K, MMAX = 2304, 8192, 8
TILE = 16
NT = N // TILE  # 144
TG = 16  # tile groups
TPG = NT // TG  # 9 tiles (= waves) a CTA
HD = 64
NQH, NKH = 16, 2  # q / kv heads a rank
NQK = NQH + NKH  # 18 q/k heads
QKG = NQK // 2  # 9 qk groups (2 heads each)
VT0 = NQK * HD // TILE  # 72: first v/og tile
GRID = 256
HLT_WORDS = 8 + 8 * GRID
TIMEOUT_TICKS = 2 * 100_000_000  # 2 s


def tile_of(g, w):
    """Host-side copy of the tile map (the kernel computes the same with selects)."""
    if g < QKG:
        return 8 * g + w if w < 8 else VT0 + g
    return 9 * g + w


def _check_map():
    tiles = sorted(tile_of(g, w) for g in range(TG) for w in range(TPG))
    assert tiles == list(range(NT)), "tile map is not a permutation"
    for g in range(QKG):  # qk groups hold two whole q/k heads
        assert {tile_of(g, w) // 4 for w in range(8)} == {2 * g, 2 * g + 1}


_check_map()


def _addr(p):
    return fx.Int64(ptrtoint(p))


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


def _waitvm(n):
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({n})", "", has_side_effects=True)


@traced
def _wait_ctr(cnt_a, target, cur0, failed, t0, which, hlt_a, bid, sleep):
    """Poll thread: spin until (int32)(counter - target) >= 0, starting from the already loaded value cur0, bounded
    by TIMEOUT_TICKS since t0. A timeout writes (1, cur, target, bid, time, which) to HLT[8 + 8 bid] and the sticky
    HLT[0]. Returns (cur, failed')."""
    cur = cur0
    late = fx.Int32(0)
    while ((cur - target) < 0) & (late == 0) & (failed == 0):
        rocdl.s_sleep(sleep)
        cur = poll_agent(cnt_a)
        late = (memrealtime() - t0 > TIMEOUT_TICKS).select(fx.Int32(1), fx.Int32(0))
    if late != 0:
        h_rs = _rs(hlt_a, HLT_WORDS * 4)
        at = fx.Int32(memrealtime() & 0x7FFFFFFF)
        rec = [
            fx.Int32(1),
            cur,
            target,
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
    return cur, failed | late
