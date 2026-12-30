# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gated residual (`hc`) as `one` runs it: TP1, on 256 CTAs.

- The state carries the sum of squares of every 64 columns of a (row, stream),
  `rsq` (`[rows][HC][rsq_groups]` f32), in place of its reciprocal RMS: the lanes
  that write a piece of the state hold what its sum needs, so a block's output is
  added to the state by any split of the columns. A mix sums a stream's `rsq`
  where it normalizes. `squares` computes them for a state from vLLM.
- `mix_down` cuts the down GEMM into 64 rows by one K chunk, one unit on every
  CTA; the injection rows ride on the first group's units. `mix_reduce` sums the
  slices.
- `combine` adds a block's output to the state straight from the output
  projection's partials, `add_block` from any lane's eight columns.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    CM_DEV,
    bf16_round,
    butterfly,
    ld,
    ld_i32x4,
    pack_bf16,
    pack_bf16x8,
    rsqrt,
    sigmoid,
    silu,
    st,
    traced,
    unpack_bf16x8,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, HC, WAVES
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import hc, tiled

REDUCE_LANES = 4  # lanes that share the slices of four rows in `mix_reduce`


def i32(v):
    return fx.Int32(v)


# --------------------------------------------------------------------------
# the state's sums of squares
# --------------------------------------------------------------------------


def rsq_groups(sh) -> int:
    return sh.HIDDEN // 64


def _rrms(sh, raw, offsets, eps: float):
    """The reciprocal RMS from a lane's sums `raw`, the lanes `lane ^ offsets`
    together holding all of the stream's."""
    values = [v[e] for v in raw for e in range(v.numel)]
    total = values[0]
    for v in values[1:]:
        total = total + v
    mean = butterfly(total, offsets) / fx.Float32(sh.HIDDEN)
    return rsqrt(mean + fx.Float32(eps))


class NormedState(hc.NormedState):
    """`hc.NormedState` with the reciprocal RMS from `rsq`."""

    def __init__(self, sh, state, rsq, norm_w, eps: float):
        super().__init__(sh, state, rsq, norm_w)
        self.eps = eps

    def issue(self, token, k):
        sh = self.sh
        x = ld_i32x4(self.state, (token * i32(sh.HC_HIDDEN) + k) // i32(2), CM_DEV)
        w = ld_i32x4(self.norm_w, k // i32(2))
        # a chunk's 16 lanes of a token hold two of the stream's sums each
        stream = token * i32(HC) + k // i32(sh.HIDDEN)
        at = stream * i32(rsq_groups(sh)) + k % i32(tiled.CHUNK) // i32(4)
        return [x, w, ld(self.rrms, at, fx.Float32, 2, cm=CM_DEV)]

    def convert(self, raw):
        x, w, sums = raw
        r = _rrms(self.sh, [fx.Vector(sums)], (8, 4, 2, 1), self.eps)
        return super().convert([x, w, r])


class UpLoads(hc.UpLoads):
    """`hc.UpLoads` with the reciprocal RMS from `rsq`."""

    def __init__(self, g, gemm, w_up, state, rsq, norm_w, rows: int, eps: float):
        self.sh, self.eps = g.sh, eps
        super().__init__(g, gemm, w_up, state, rsq, norm_w, rows)

    def rms_loads(self, g, rrms, token, live, rows: int):
        # `rrms`: `rsq` here
        # a quarter of the stream's sums for each of the wave's four lanes
        # `lane % 16 == token % 16`
        n = rsq_groups(self.sh)
        at = (token * i32(HC) + g.wave) * i32(n) + g.lane // i32(16) * i32(n // 4)
        nbytes = rows * HC * n * 4
        return [
            ld(rrms, at + i32(4 * h), fx.Float32, 4, CM_DEV, nbytes, live)
            for h in range(n // 16)
        ]

    def rms(self):
        return [_rrms(self.sh, r, (32, 16), self.eps) for r in self.rrms]


@traced
def squares(g, state, rsq, rows: int):
    """`rsq` of a state that came from outside the kernels, a wave a (row,
    stream)."""
    sh = g.sh
    reps = sh.HIDDEN // 512  # a lane's 8-column pieces
    for unit in range(g.bid * WAVES + g.wave, rows * HC, BLOCKS * WAVES):
        words = [
            ld_i32x4(state, (unit * sh.HIDDEN + (i * 64 + g.lane) * 8) // 2, CM_DEV)
            for i in range(reps)
        ]
        for i in range_constexpr(reps):
            sq = _square_sum(unpack_bf16x8(words[i]))
            if g.lane % 8 == 0:
                st(rsq, unit * rsq_groups(sh) + i * 8 + g.lane // 8, sq, CM_DEV)


def _square_sum(v):
    """The sum of squares of eight lanes' (`lane ^ 7`) eight columns each."""
    sq = v[0] * v[0]
    for e in range(1, 8):
        sq = sq + v[e] * v[e]
    return butterfly(sq, (4, 2, 1))


# --------------------------------------------------------------------------
# the mix
# --------------------------------------------------------------------------


def _splits(sh) -> int:
    return sh.HC_HIDDEN // tiled.CHUNK


def _groups(sh) -> int:
    """The down GEMM's 64-row groups."""
    return sh.LOWRANK // tiled.ROWS


def fits(sh) -> bool:
    """The down GEMM is one unit a CTA."""
    return _splits(sh) * _groups(sh) == BLOCKS


def part_words(sh, rows: int) -> int:
    """`mix_down`'s partials: `[slice][token][LOWRANK]`, then `[slice][token][HC]`."""
    return _splits(sh) * rows * (sh.LOWRANK + HC)


def down_loads(g, w_di):
    """The CTA's down weights: its wave's 16 rows, and on wave 0 of the first
    group the injection rows."""
    sh = g.sh
    group, split = g.bid % i32(_groups(sh)), g.bid // i32(_groups(sh))
    weights, quad = hc.down_weights(sh, w_di), g.lane // i32(16)
    row = group * i32(64) + g.wave * i32(16) + g.lane % i32(16)
    inject = i32(sh.LOWRANK) + g.lane % i32(16)
    first = (group == 0) & (g.wave == 0)
    return [
        [
            weights.issue(row, split, quad),
            weights.issue(inject, split, quad, first),
        ]
    ]


@traced
def mix_down(g, gemm, source, w_di, part, rows: int, pending=None):
    """The CTA's unit of `source @ W_di.T` to `part`. `pending`: its
    `down_loads`."""
    sh = g.sh
    group, split = g.bid % i32(_groups(sh)), g.bid // i32(_groups(sh))
    two = tiled.Gemm(gemm.page, rows, g.tid, mtiles=2, stream=True)
    loads = down_loads(g, w_di) if pending is None else pending
    acc = two.run(source, hc.down_weights(sh, w_di), None, split, 1, loads)
    row = group * 64 + g.wave * 16 + g.lane // 16 * 4
    for t in range_constexpr(two.tiles):
        token = i32(t * 16) + g.lane % 16
        if token < rows:
            st(part, (split * rows + token) * sh.LOWRANK + row, acc[0][t], CM_DEV)
    if (group == 0) & (g.wave == 0) & (g.lane < 16):
        for t in range_constexpr(two.tiles):
            token = i32(t * 16) + g.lane
            if token < rows:
                at = _splits(sh) * rows * sh.LOWRANK + (split * rows + token) * HC
                st(part, at, acc[1][t], CM_DEV)


@traced
def mix_reduce(g, part, down, inj, rows: int):
    """`hc.mix_reduce` of `mix_down`'s partials: four rows of a token on
    `REDUCE_LANES` lanes; the tokens' injection rows come last."""
    sh = g.sh
    quads = sh.LOWRANK // 4
    items, each = rows * (quads + 1), _splits(sh) // REDUCE_LANES
    per_wave = 64 // REDUCE_LANES
    for run in range(g.mirror, -(-items // per_wave), BLOCKS * WAVES):
        item, sub = run * per_wave + g.lane // REDUCE_LANES, g.lane % REDUCE_LANES
        valid = item < items
        item = valid.select(item, i32(items - 1))
        main = item < rows * quads
        token = main.select(item // quads, item - rows * quads)
        quad = item % quads
        loads = []
        for s in range_constexpr(each):
            row = (sub * each + s) * rows + token
            at = main.select(
                row * sh.LOWRANK + quad * 4,
                _splits(sh) * rows * sh.LOWRANK + row * HC,
            )
            loads.append(ld(part, at, fx.Float32, 4, cm=CM_DEV))
        v = [loads[0][e] for e in range(4)]
        for s in range_constexpr(1, each):
            v = [v[e] + loads[s][e] for e in range(4)]
        v = [bf16_round(butterfly(x, (2, 1))) / fx.Float32(HC) for x in v]
        if valid & (sub == 0):
            if main:
                words = [
                    pack_bf16(silu(v[0]), silu(v[1])),
                    pack_bf16(silu(v[2]), silu(v[3])),
                ]
                st(
                    down,
                    (token * sh.LOWRANK + quad * 4) // 2,
                    fx.Vector.from_elements(words, fx.Int32),
                    CM_DEV,
                )
            else:
                scale = [2.0 * sigmoid(x) for x in v]
                st(inj, token * HC, fx.Vector.from_elements(scale, fx.Float32), CM_DEV)


# --------------------------------------------------------------------------
# a block's output into the state
# --------------------------------------------------------------------------


def block_loads(sh, state, inj, token, col):
    """What `add_block` needs: the token's injection scales and columns `col ..
    col + 7` of its streams."""
    return (
        ld(inj, token * i32(HC), fx.Float32, 4, cm=CM_DEV),
        [
            ld_i32x4(
                state,
                (token * i32(sh.HC_HIDDEN) + i32(s * sh.HIDDEN) + col) // i32(2),
                CM_DEV,
            )
            for s in range(HC)
        ],
    )


@traced
def add_block(g, state, rsq, token, col, y, live, loaded):
    """`state[token, s] = bf16(state + y inj[token, s])` on a lane's eight columns
    `col ..` of every stream, and the `rsq` of the 64 columns the lanes `lane ^
    7` hold. `y`: rounded to bf16; `loaded`: `block_loads`."""
    sh = g.sh
    scale, xs = loaded
    for s in range_constexpr(HC):
        x = unpack_bf16x8(xs[s])
        out = [bf16_round(x[e] + y[e] * scale[s]) for e in range(8)]
        sq = _square_sum(out)
        if live:
            at = token * sh.HC_HIDDEN + s * sh.HIDDEN + col
            st(state, at // 2, pack_bf16x8(out), CM_DEV)
            if g.lane % 8 == 0:
                st(rsq, (token * HC + s) * rsq_groups(sh) + col // 64, sq, CM_DEV)


@traced
def combine(g, part, splits: int, state, inj, rsq, rows: int):
    """The output projection's partials (`[split][token][HIDDEN]`) into the state,
    a lane eight columns of a token."""
    sh = g.sh
    pieces = sh.HIDDEN // 8
    for run in range(g.spread, rows * (pieces // 64), BLOCKS * WAVES):
        item = run * 64 + g.lane
        token, col = item // pieces, item % pieces * 8
        ps = [
            [
                ld(
                    part,
                    (i32(s * rows) + token) * sh.HIDDEN + col + 4 * h,
                    fx.Float32,
                    4,
                    cm=CM_DEV,
                )
                for h in range(2)
            ]
            for s in range(splits)
        ]
        loaded = block_loads(sh, state, inj, token, col)
        y = [ps[0][e // 4][e % 4] for e in range(8)]
        for s in range_constexpr(1, splits):
            y = [y[e] + ps[s][e // 4][e % 4] for e in range(8)]
        y = [bf16_round(v) for v in y]
        add_block(g, state, rsq, token, col, y, fx.Boolean(True), loaded)
