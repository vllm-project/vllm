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
bytes a link, one hop more. Every rank reads the same bits either way."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.common.sync import Addr, poll_sent, put_sent, sent_word
from vllm.models.ergo.amd.mono.ops import bf16_pair, bf2_f32, traced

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


def _sum_words(own, s, t, col, live, tp):
    """The TP ranks' words of (t, col) in `own`, summed in fp32 in rank order."""
    ws = poll_sent(own, [_word(src, s, t, col) for src in range(tp)], [live] * tp)
    acc0, acc1 = bf2_f32(ws[0])
    for src in range_constexpr(1, tp):
        lo, hi = bf2_f32(ws[src])
        acc0 = acc0 + lo
        acc1 = acc1 + hi
    return acc0, acc1


@traced
def push(c, region, t, col, vs):
    """This rank's bf16 partial pair `vs` of (token t, columns col, col + 1)."""
    tp = c["tp"]
    own_cols = H // tp
    at = _word(c["rank"], c["S"], t, col)
    w = sent_word(bf16_pair(vs[0], vs[1]))
    if fx.const_expr(two_shot(c["S"])):
        put_sent(_peer_at(c["peer"][region], col // own_cols, tp), at, w)
    else:
        for p in range_constexpr(tp):
            put_sent(c["peer"][region][p], at, w)


@traced
def reduce(c, region, t, col, live):
    """The fp32 sum (rank order) of every rank's pair of (token t, columns
    col, col + 1). A sentinel word has one reader: a caller whose `t` repeats
    another thread's (a padding pass) passes `live` False and gets garbage."""
    s, tp = c["S"], c["tp"]
    own_cols = H // tp
    own = c["peer"][region + "_own"]
    if fx.const_expr(not two_shot(s)):
        return _sum_words(own, s, t, col, live, tp)
    owner = col // own_cols
    lo, hi = fx.Float32(0.0), fx.Float32(0.0)
    if owner == c["rank"]:
        lo, hi = _sum_words(own, s, t, col, live, tp)
        w = sent_word(bf16_pair(lo, hi))
        if live:
            for p in range_constexpr(tp):
                if p != c["rank"]:
                    put_sent(c["peer"][region][p], _word(owner, s, t, col), w)
    else:
        lo, hi = bf2_f32(poll_sent(own, [_word(owner, s, t, col)], [live])[0])
    return lo, hi
