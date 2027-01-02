# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: B023
# Adapted from the stage closures of kernel.py in this package.

"""Row groups of a wide launch of the Flash layer kernel (an MTP verify step,
`tpr` rows a request, with block-FP8 experts): a projection task takes the
step's rows a group at a time, as many as X holds, and keeps its weights in
registers. A row's sums are the same MFMAs on the same words whatever its group.
The stages are traced inside the kernel body of `kernel.py`, which hands them
the names they use from there (`c`)."""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.models.glm5next.amd.specialized_decode.mono.config import HIDDEN
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import O_TILE
from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
    row_groups,
)
from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
    BLOCKS,
    CM_SYS,
    THREADS,
)
from vllm.models.glm5next.amd.specialized_decode.mono.ops import traced

# the kernel-body names these helpers take from `c`
ROWS_NAMES = (
    "S SY W X_WORDS emit_out lane lds_ld lds_st mb mma_units outs peer_dst peer_slot "
    "poll put_bf rank reduce_rows run_units stamp start tid wave xs"
)


def kernel_names(scope, *tables):
    """The names of `tables` (the stage files' `*_NAMES`) out of `scope`: the
    `c` a stage takes the kernel body's names from."""
    return {name: scope[name] for table in tables for name in table.split()}


def rows_at_once(c, k):
    """Rows of a bf16 [k] input a projection task stages in X at once: the
    columns of its MFMA tiles."""
    return min(c["S"], 16, c["X_WORDS"] // (k // 2))


def row_of(first, n):
    """The step's row of row `n` of the group that starts at row `first`."""
    return n if first == 0 else first + n


@traced
def stage_rows(c, box, K, first, count):
    """Poll rows first .. first + count - 1's bf16 [K] vectors of mailbox `box`
    into LDS words `n * K / 2 ..` (n from 0), the B operand layout of the kernel
    body's `unit_rm`."""
    tid, xs, poll, lds_st = c["tid"], c["xs"], c["poll"], c["lds_st"]
    nq = count * K // 4
    full = nq // THREADS
    if const_expr(first > 0):
        box = box + fx.Int64(first * K * 4)
    if const_expr(full > 0):
        got = poll([(box, (tid + i * THREADS) * 2, 2) for i in range(full)])
        for i in range_constexpr(full):
            for j in range_constexpr(2):
                lds_st(
                    xs,
                    (tid + i * THREADS) * 2 + j,
                    got[i][j].bitcast(fx.Float32),
                )
    if const_expr(nq % THREADS):
        q = tid + full * THREADS
        if q < nq:
            v = poll([(box, q * 2, 2)])[0]
            for j in range_constexpr(2):
                lds_st(xs, q * 2 + j, v[j].bitcast(fx.Float32))


def each_row_group(c, per, stage, make_unit, cpw, batch, pre, done, keep=True):
    """One projection task on every row of the step, `per` rows at a time (what X
    holds of their input). `stage(first, count)` puts rows first .. first + count
    - 1 at the B columns 0 .. of the task's units; then the units' MFMAs and
    `done(first, count, sums)`. The units are issued once and stay in registers
    for the later groups, or without `keep` (a task of many units) are issued
    again a group."""
    run_units, mma_units = c["run_units"], c["mma_units"]
    units = list(pre or ())

    def issue(kb):
        units.append(make_unit(kb))
        return units[-1]

    groups = row_groups(c["S"], per)
    for gi in range_constexpr(len(groups)):
        first, count = groups[gi]
        if const_expr(gi > 0):
            # the next rows overwrite these
            gpu.barrier()
        stage(first, count)
        gpu.barrier()
        if const_expr(gi == 0 or not keep):
            acc = run_units(issue, cpw, batch, pre if gi == 0 else None)
        else:
            acc = mma_units([fx.Float32(0.0) for _ in range(4)], units)
        done(first, count, acc)


def run_row_groups(c, per, stage, make_unit, cpw, batch, pre, emit, tiles=1):
    """`each_row_group` with the sums of `tiles` 16-row tiles a task to
    `emit(row_local, row, value)`."""
    reduce_rows = c["reduce_rows"]

    def done(first, count, acc):
        reduce_rows(tiles, acc, lambda rl, n, v: emit(rl, row_of(first, n), v), count)

    each_row_group(c, per, stage, make_unit, cpw, batch, pre, done)


@traced
def oproj(c, unit_of, K, cpw, ahead):
    """The o_proj partial -> every peer's attention region: one task a 16-row tile
    of the row-major [HIDDEN, K] weight, the step's rows in groups.
    `unit_of(row0, chunk)` issues one K chunk (`cpw` a wave, prefetched `ahead`
    at a time) of the weight, its B columns `n_sel(rows_at_once(c, K))`."""
    S, W, SY, rank = c["S"], c["W"], c["SY"], c["rank"]
    lane, wave, outs = c["lane"], c["wave"], c["outs"]
    peer_slot, peer_dst = c["peer_slot"], c["peer_dst"]
    mb, put_bf, lds_ld = c["mb"], c["put_bf"], c["lds_ld"]
    stamp, start, emit_out = c["stamp"], c["start"], c["emit_out"]
    attn_base = fx.Int64(SY["attn"]) + fx.Int64(peer_slot) * fx.Int64(
        SY["_part_stride"]
    )
    for t in range(start("oproj"), HIDDEN // O_TILE, BLOCKS):
        t = fx.Int32(t)
        stamp("oproj")
        row0 = t * O_TILE

        def u_o(kb):
            return unit_of(row0, wave * cpw + kb)

        pre = [u_o(kb) for kb in range(ahead)]
        run_row_groups(
            c,
            rows_at_once(c, K),
            lambda first, count: stage_rows(c, mb("o_in"), K, first, count),
            u_o,
            cpw,
            ahead,
            pre,
            emit_out(O_TILE),
        )
        gpu.barrier()
        if wave < W:
            pair_count = S * O_TILE // 2
            for batch in range_constexpr((pair_count + 63) // 64):
                pair = lane + batch * 64
                if pair < pair_count:
                    si = pair // (O_TILE // 2)
                    ri = (pair % (O_TILE // 2)) * 2
                    put_bf(
                        peer_dst + attn_base,
                        (rank * S + si) * HIDDEN + row0 + ri,
                        [
                            lds_ld(outs, si * O_TILE + ri),
                            lds_ld(outs, si * O_TILE + ri + 1),
                        ],
                        CM_SYS,
                    )
        gpu.barrier()
