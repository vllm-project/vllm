# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launch's TP all-reduces of bf16 [S, H] partials over the peer regions
`[src rank][token][hidden / 2]` of sentinel words (`common.sync`: a bf16 pair a
word, no tag, re-armed by its one reader). One-shot at a few rows: every rank
pushes its partial to every rank, which sums them in rank order. Two-shot
above (`two_shot`): a rank pushes each column only to the column's owner
(rank col / (H / TP)), which sums the ranks' partials in rank order and pushes
the bf16 sum to every other rank's slot [owner] (free there: the owner pushes
its partial of its own columns only to itself); 2 / 8 of the one-shot's
bytes a link, one hop more. Every rank reads the same bits either way. With
`row_owners` a partial goes to its row's owner instead, which finishes the row
(`stages.row_owners`)."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.common.sync import (
    Addr,
    poll_sent_many,
    put_sent,
    rearm_sent,
    sent_word,
)
from vllm.models.ergo.amd.mono.ops import bf2_f32, bf16_pair, traced

H = L.HIDDEN


def two_shot(s):
    return s > 4


def _peer_at(peers, p, tp):
    """`peers[p]` for a traced rank p."""
    v = peers[0].value
    for q in range(1, tp):
        v = (p == q).select(peers[q].value, v)
    return Addr(peers[0].region, peers[0].space, v)


def _word(src, s, t, col):
    """The sentinel word of (source rank, token t, columns col, col + 1)."""
    return ((src * s + t) * H + col) // 2


@traced
def push(c, region, t, col, vs, src=None):
    """This rank's bf16 partial pair `vs` of (token t, columns col, col + 1)
    (`src`: the partial's slot, this rank's by default)."""
    tp = c["tp"]
    own_cols = H // tp
    at = _word(c["rank"] if src is None else src, c["S"], t, col)
    w = sent_word(bf16_pair(vs[0], vs[1]))
    if fx.const_expr(two_shot(c["S"])):
        # to the rank that sums it: the column's owner, or the row's
        dest = t % tp if fx.const_expr(c["row_owners"]) else col // own_cols
        put_sent(_peer_at(c["peer"][region], dest, tp), at, w)
    else:
        for p in range_constexpr(tp):
            put_sent(c["peer"][region][p], at, w)


@traced
def reduce_many(c, items):
    """The fp32 sum (rank order) of every rank's pair of (token t, columns
    col, col + 1) for every item (region, t, col, live) of this thread's
    column pair `col` (one col), in one wait: no poll waits behind another's
    re-arm or pushes. A sentinel word has one reader: an item whose `t`
    repeats another thread's (a padding pass) passes `live` False and gets
    garbage. Returns [(lo, hi)]."""
    s, tp, rank = c["S"], c["tp"], c["rank"]
    col = items[0][2]
    own = {r: c["peer"][r + "_own"] for r, _, _, _ in items}
    if fx.const_expr(not two_shot(s)):
        specs = [
            (own[r], _word(src, s, t, col), lv)
            for r, t, _, lv in items
            for src in range(tp)
        ]
        ws = poll_sent_many(specs)
        for r, t, _, lv in items:
            rearm_sent(own[r], [_word(src, s, t, col) for src in range(tp)], [lv] * tp)
        return [_rank_sum(ws[i * tp : (i + 1) * tp]) for i in range(len(items))]
    owner = col // (H // tp)
    n = len(items)
    out = fx.Vector.filled(2 * n, 0.0, fx.Float32)
    if owner == rank:
        wo = poll_sent_many(
            [
                (own[r], _word(src, s, t, col), lv)
                for r, t, _, lv in items
                for src in range(tp)
            ]
        )
        sums = [_rank_sum(wo[i * tp : (i + 1) * tp]) for i in range(n)]
        for i in range_constexpr(len(items)):
            r, t, _, lv = items[i]
            w = sent_word(bf16_pair(sums[i][0], sums[i][1]))
            if lv:
                for p in range_constexpr(tp):
                    if p != rank:
                        put_sent(c["peer"][r][p], _word(owner, s, t, col), w)
        for r, t, _, lv in items:
            rearm_sent(own[r], [_word(src, s, t, col) for src in range(tp)], [lv] * tp)
        out = fx.Vector.from_elements([x for lh in sums for x in lh], fx.Float32)
    else:
        wn = poll_sent_many(
            [(own[r], _word(owner, s, t, col), lv) for r, t, _, lv in items]
        )
        for r, t, _, lv in items:
            rearm_sent(own[r], [_word(owner, s, t, col)], [lv])
        out = fx.Vector.from_elements([x for w in wn for x in bf2_f32(w)], fx.Float32)
    return [(out[2 * i], out[2 * i + 1]) for i in range(n)]


def _rank_sum(ws):
    """Words of the TP ranks summed in fp32 in rank order."""
    acc0, acc1 = bf2_f32(ws[0])
    for w in ws[1:]:
        lo, hi = bf2_f32(w)
        acc0 = acc0 + lo
        acc1 = acc1 + hi
    return acc0, acc1
