# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An index source's indexer projections inside K1 (`MonoBuild.ixp_kv` /
`ixp_w`, gfx950, plain fp8 KV only): the compressor's kv_score
(`fused_wkv_wgate`, bf16 [kv_rows, 5120] -> f32) and the indexer's
weights_proj (bf16 [w_rows, 5120] -> bf16), both on K1's normed input rows,
which this launch stores (`store_normed`, device scope) before it publishes
X8. vLLM's indexer then starts from the compressor and the indexer's wq_b
instead of two GEMMs (`index_select.select`).

The router's GEMV tile (`router`): 16 rows, K in four parts, each part's eight
wave partials summed in wave order. A part is a task, on every CTA of the grid
(a CTA alone streams a whole tile's 160 KB too slowly); part 0's CTA sums the
four parts in part order in f32 from tagged pairs (the others put theirs) and
stores the row. vLLM's GEMMs sum in another order, so the outputs are not
bitwise vLLM's: the path is kept to the plain fp8 KV cache, whose numerics
are checked against tolerances (fp8_ds_mla builds never take it).

Part 0's wait is bounded: past `SPIN_LIMIT` re-polls it sets the sticky error
word (the block's sixth word, index 5) and goes on. The runner points that word
at its tag-free waits' sticky word (`DSV41MonoLayer.err_word`), which it
asserts is 0 once a step, so a part that never lands fails the step.

The block (`ixp`, a fixed pointer a layer: graph-safe) holds six i64 words:
kv weight, w weight, kv out, w out, the partials' mailbox, the error word.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.waits import WAIT_ERR_IXP_PART_WAIT
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_NT,
    row_sum,
    rsrc,
    traced,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, first_task
from vllm.models.deepseek_v41.amd.mono.common.sync import sreg
from vllm.models.deepseek_v41.amd.mono.stages.router import (
    PARTS,
    ROWS,
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)

TILE = 16  # tokens a router tile's MFMA columns hold
MAX_TOKENS = 48
SPIN_LIMIT = 1 << 22
BLOCK_WORDS = 6


def ixp_tasks(kv_rows: int, w_rows: int) -> int:
    """Part tasks: (row tile, K part)."""
    assert kv_rows % ROWS == 0 and w_rows % ROWS == 0
    return (kv_rows // ROWS + w_rows // ROWS) * PARTS


def mailbox_pairs(kv_rows_max: int = 1024, w_rows_max: int = 64) -> int:
    return ixp_tasks(kv_rows_max, w_rows_max) * MAX_TOKENS * ROWS


def _ptrs(blk):
    r = rsrc(blk)
    words = []
    for w0 in range_constexpr(0, 2 * BLOCK_WORDS, 4):
        v = fx.Vector(bo.buffer_load(r, w0, vec_width=4, is_scalar=True))
        words += [v[i] for i in range(4)]
    out = []
    for i in range(BLOCK_WORDS):
        lo, hi = fx.Int32(words[2 * i]), fx.Int32(words[2 * i + 1])
        out.append((fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF)))
    return out


@traced
def _poll_bounded(mbox, idxs, tag, err):
    """The f32 payloads of pairs `idxs` once their tags are `tag`; past
    SPIN_LIMIT re-polls the sticky error word is set and the stale values
    returned."""

    def load_all():
        words = []
        for i in idxs:
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(mbox), i * 2, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            words += [w[0], w[1]]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[1] != tag
        for e in range_constexpr(3, 2 * len(idxs), 2):
            bad = bad | (v[e] != tag)
        return bad

    v = load_all()
    n = fx.Int32(0)
    while pending(v) & (n < SPIN_LIMIT):
        rocdl.s_sleep(1)
        v = load_all()
        n = n + 1
    if pending(v):
        bo.buffer_store(
            fx.Int32(WAIT_ERR_IXP_PART_WAIT), rsrc(err), 0, cache_modifier=CM_DEV
        )
    return [v[2 * q].bitcast(fx.Float32) for q in range(len(idxs))]


@traced
def _task(c, s, kv_rows, w_rows, ptrs, normed, u, wvs):
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    tag = c["mb"].tag
    n_kv = kv_rows // ROWS
    w_kv, w_w, o_kv, o_w, mbox, err = ptrs
    tile_all, part = u // PARTS, u % PARTS
    is_kv = tile_all < fx.Int32(n_kv)
    tile = is_kv.select(tile_all, tile_all - fx.Int32(n_kv))
    for t0 in range_constexpr(0, s, TILE):
        nt = min(TILE, s - t0)
        xvs = router_x_loads(normed, part, nt, lane, wave, CM_DEV, t0)
        router_tile_mfma(wvs, xvs, lane, wave, red)
        gpu.barrier()
        r = tid % ROWS
        tl = fx.min(tid // ROWS, nt - 1)
        mine = row_sum(red, r, tl)
        gpu.barrier()
        # pair (tile, part, token, row)
        at = ((tile_all * PARTS + part) * MAX_TOKENS + t0 + tl) * ROWS + r
        if tid < ROWS * nt:
            if part != 0:
                c["mb"].put(sreg(mbox, 0, "ixp"), at, mine)
            else:
                o = _poll_bounded(
                    mbox,
                    [at + q * MAX_TOKENS * ROWS for q in range(1, PARTS)],
                    tag,
                    err,
                )
                tot = mine
                for q in range_constexpr(PARTS - 1):
                    tot = tot + o[q]
                t = t0 + tl
                if is_kv:
                    bo.buffer_store(tot, rsrc(o_kv), t * kv_rows + tile * ROWS + r)
                else:
                    bo.buffer_store(
                        tot.to(fx.BFloat16), rsrc(o_w), t * w_rows + tile * ROWS + r
                    )


def _weights(c, kv_rows, ptrs, u):
    n_kv = kv_rows // ROWS
    tile_all, part = u // PARTS, u % PARTS
    is_kv = tile_all < fx.Int32(n_kv)
    w = is_kv.select(ptrs[0], ptrs[1])
    tile = is_kv.select(tile_all, tile_all - fx.Int32(n_kv))
    return router_weight_loads(w, tile, part, c["lane"], c["wave"], CM_NT)


def ixp_prefetch(c, kv_rows, w_rows, blk, base=0):
    """The weight operands of this CTA's first part task (loads only; a CTA
    without a task loads the last task's, unused)."""
    n = ixp_tasks(kv_rows, w_rows)
    u = fx.min(first_task(fx.block_idx.x, base), n - 1)
    return _weights(c, kv_rows, _ptrs(blk), u)


@traced
def stage_ixp(c, s, kv_rows, w_rows, blk, normed, base=0, wvs0=None):
    """This CTA's part tasks (placed from CTA `base`, at most two) of the
    projections; `wvs0`: its first task's weights (`ixp_prefetch`), if issued."""
    n = ixp_tasks(kv_rows, w_rows)
    assert n <= 2 * BLOCKS
    ptrs = _ptrs(blk)
    u0 = first_task(fx.block_idx.x, base)
    if u0 < n:
        wvs = _weights(c, kv_rows, ptrs, u0) if wvs0 is None else wvs0
        _task(c, s, kv_rows, w_rows, ptrs, normed, u0, wvs)
    if const_expr(n > BLOCKS):
        u1 = u0 + BLOCKS
        if u1 < n:
            _task(
                c, s, kv_rows, w_rows, ptrs, normed, u1, _weights(c, kv_rows, ptrs, u1)
            )
