# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QSA layer's projections in `qsa_front`: vLLM's `qkv_proj` and the
indexer's `index_qk_proj` (both bf16, read in place) on the launch's `x`,
as one grid phase.

- `qkv`: `x @ W_qkv.T` ([q | gate] per head, then k, v: QKVParallelLinear's
  rank shard, `Shard.QKV` rows) in `QKV_SPLITS` K slices a 64-row group,
  folded by the group's last arriving unit, which stores the group's bf16
  columns of `qkv_out` [rows, QKV].
- `ix`: `x @ W_ix.T` (the replicated indexer Q heads then K, `IX` rows)
  likewise in `IX_SPLITS` slices, on the CTAs after the `qkv` units, into
  `ix_out` [rows, IX].

Each output is the f32 sum of its splits' partials in split order, rounded
to bf16 once, as the stock bf16 GEMMs round their f32 accumulators.

`proj_wide` and `sum_wide` (`one`) are both projections as one GEMM of 192-row
groups by `WIDE_SPLITS` K slices, summed behind a grid barrier by every CTA.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    CM_DEV,
    ld,
    pack_bf16,
    pack_bf16x8,
    st,
    traced,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
    BLOCKS,
    MODELS,
    WAVES,
    shard,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import tiled

IX_HEADS, IX_DIM = 4, 128  # the indexer's query heads (one key head), dims
IX = (IX_HEADS + 1) * IX_DIM  # 640, replicated
QKV_SPLITS = {1: 1, 2: 2}  # by TP; Qwen3.8-Flash-Next: 208 units at both
IX_SPLITS = 4  # 10 row groups x 4 = 40 units, after qkv's
WIDE_SPLITS, WIDE_TILES = 4, 3  # `proj_wide`'s K slices, and 64-row tiles a unit
# by TP: the ix groups' first fold counter (after the qkv groups')
FOLD_IX = {1: 256, 2: 128}


def i32(v):
    return fx.Int32(v)


def qkv_plan(sh):
    return tiled.SplitK(sh.QKV, sh.HIDDEN, QKV_SPLITS[sh.TP])


def ix_plan(sh):
    return tiled.SplitK(IX, sh.HIDDEN, IX_SPLITS)


def partial_words(sh, rows: int) -> int:
    """f32 words of split-K partials the phase needs: qkv's, then ix's."""
    return qkv_plan(sh).partial_words(rows) + ix_plan(sh).partial_words(rows)


# the ix units follow the qkv units on the grid (`proj`): on 256 CTAs a CTA
# runs one of the two, on fewer the CTAs past the qkv units' last round take
# them
_SHARDS = [shard(tp, name) for name, m in MODELS.items() for tp in m.MAX_TOKENS]
assert BLOCKS < 256 or all(
    qkv_plan(sh).units + ix_plan(sh).units <= BLOCKS for sh in _SHARDS
)
assert all(qkv_plan(sh).groups <= FOLD_IX[sh.TP] for sh in _SHARDS)


@traced
def _store_rows(out, cols: int, rows: int, first, lane, acc):
    """A fold's summed rows `r .. r + 3` (output columns) of each token,
    rounded to bf16, at `out[token, r]`."""
    col = first + lane // i32(16) * i32(4)
    for t in range_constexpr(len(acc)):
        token = i32(t * 16) + lane % i32(16)
        if token < i32(rows):
            v = acc[t]
            words = fx.Vector.from_elements(
                [pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3])], fx.Int32
            )
            st(out, (token * i32(cols) + col) // i32(2), words)


def _store_bf16(out, cols: int, rows: int):
    def finish(group, first, lane, acc):
        _store_rows(out, cols, rows, first, lane, acc)

    return finish


@traced
def proj(g, gemm, sh, w_qkv, w_ix, x, qkv_out, ix_out, part, rows: int):
    """Both projections of the step's `rows` rows of `x` [rows, HIDDEN]
    bf16 (written earlier in the launch); `part`: the scratch's partials."""
    source = tiled.Source(x, sh.HIDDEN)
    plan = qkv_plan(sh)
    epi, after = tiled.fold(g, gemm, plan, part, 0, _store_bf16(qkv_out, sh.QKV, rows))
    tiled.gemm_units(
        g.bid,
        BLOCKS,
        gemm,
        source,
        tiled.Bf16Weights(w_qkv, sh.QKV, sh.HIDDEN),
        plan,
        epi,
        after,
    )
    iplan = ix_plan(sh)
    ipart = fx.Int64(part) + fx.Int64(plan.partial_words(rows) * 4)
    iepi, iafter = tiled.fold(
        g, gemm, iplan, ipart, FOLD_IX[sh.TP], _store_bf16(ix_out, IX, rows)
    )
    weights = tiled.Bf16Weights(w_ix, IX, sh.HIDDEN)
    for unit in range(g.bid - i32(plan.units), i32(iplan.units), i32(BLOCKS)):
        if unit >= i32(0):
            group, split, firsts, rws = tiled.unit_rows(iplan, unit, gemm.tid)
            acc = gemm.run(source, weights, rws, split * i32(iplan.per), iplan.per)
            iepi(unit, split, firsts[0], gemm.lane, acc[0])
            iafter(group, split)


# --------------------------------------------------------------------------
# both projections over the whole grid
# --------------------------------------------------------------------------


def _wide_groups(sh) -> tuple[int, int]:
    """The row groups of qkv, and of both projections; rows of the last one past
    ix's are not used."""
    rows = tiled.ROWS * WIDE_TILES
    qkv = sh.QKV // rows
    assert qkv * rows == sh.QKV, sh.QKV
    return qkv, qkv - (-IX // rows)


def wide_words(sh, rows: int) -> int:
    """f32 words of `proj_wide`'s partials: `[slice][token][row]` over every group."""
    return WIDE_SPLITS * rows * _wide_groups(sh)[1] * tiled.ROWS * WIDE_TILES


class _Rows(tiled.Bf16Weights):
    """A bf16 matrix whose last row is known in the kernel only; rows past it read
    it again."""

    def __init__(self, addr, last, cols: int):
        super().__init__(addr, 1 << 30, cols)
        self.last = last

    def issue(self, row, chunk, g, mask=None):
        row = (row < self.last).select(row, self.last)
        return super().issue(row, chunk, g, mask)


@traced
def proj_wide(g, gemm, w_qkv, w_ix, x, part, rows: int):
    """The CTA's unit of `x @ [W_qkv | W_ix].T` to `part` (`wide_words`)."""
    sh = g.sh
    unit_rows = tiled.ROWS * WIDE_TILES
    qkv_groups, groups = _wide_groups(sh)
    assert groups * WIDE_SPLITS <= BLOCKS, groups
    group, split = g.bid % i32(groups), g.bid // i32(groups)
    if g.bid < groups * WIDE_SPLITS:
        ix = group >= qkv_groups
        weights = _Rows(
            ix.select(fx.Int64(w_ix), fx.Int64(w_qkv)),
            ix.select(i32(IX - 1), i32(sh.QKV - 1)),
            sh.HIDDEN,
        )
        base = group * unit_rows
        top = base - ix.select(i32(sh.QKV), i32(0))
        three = tiled.Gemm(gemm.page, rows, g.tid, mtiles=WIDE_TILES, stream=True)
        per = sh.HIDDEN // tiled.CHUNK // WIDE_SPLITS
        mine = [top + 64 * mt + g.wave * 16 + g.lane % 16 for mt in range(WIDE_TILES)]
        acc = three.run(tiled.Source(x, sh.HIDDEN), weights, mine, split * per, per)
        for t in range_constexpr(three.tiles):
            token = i32(t * 16) + g.lane % 16
            if token < rows:
                for mt in range_constexpr(WIDE_TILES):
                    row = base + 64 * mt + g.wave * 16 + g.lane // 16 * 4
                    at = (split * rows + token) * (groups * unit_rows) + row
                    st(part, at, acc[mt][t], CM_DEV)


@traced
def sum_wide(g, part, qkv_out, ix_out, rows: int):
    """`proj_wide`'s slices summed in order and rounded to bf16 into the two
    outputs, a lane 16 rows of a token."""
    sh = g.sh
    width = _wide_groups(sh)[1] * tiled.ROWS * WIDE_TILES
    per_token = (sh.QKV + IX) // 16
    items = rows * per_token
    for run in range(g.spread, -(-items // 64), BLOCKS * WAVES):
        item = fx.min(run * 64 + g.lane, i32(items - 1))
        token, row = item // per_token, item % per_token * 16
        ps = [
            [
                ld(
                    part,
                    (i32(s * rows) + token) * width + row + 4 * h,
                    fx.Float32,
                    4,
                    cm=CM_DEV,
                )
                for h in range(4)
            ]
            for s in range(WIDE_SPLITS)
        ]
        v = [ps[0][e // 4][e % 4] for e in range(16)]
        for s in range_constexpr(1, WIDE_SPLITS):
            v = [v[e] + ps[s][e // 4][e % 4] for e in range(16)]
        if run * 64 + g.lane < items:
            for h in range_constexpr(2):
                words = pack_bf16x8(v[8 * h : 8 * h + 8])
                if row < sh.QKV:
                    st(qkv_out, (token * sh.QKV + row) // 2 + 4 * h, words)
                else:
                    st(ix_out, (token * IX + row - sh.QKV) // 2 + 4 * h, words)
