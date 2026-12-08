# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expand and select dynamic draft trees in fused kernels.

Each program handles one request. Its persistent [B, M] workspace holds token
IDs, cumulative draft log probabilities, parent slots (-1 for root children),
depths (0 for unused slots) and sibling ranks. Feedback hidden states occupy
[B, M, H] for expanded candidates and [B, H] for the draft prefill.

- dyn_init records the root's top-K children and prepares the first level.
- dyn_next records feedback and children after each forward. When another level
  remains, it prepares the W most probable candidates at the new depth.
- ddtree_build produces the same workspace from one DFlash2 block using
  per-position top-K candidates and selector scores.
- dyn_select writes the top N candidates in depth-first order, the more probable
  child first, and produces the per-request parent, depth, ancestor and children
  tables. A 1e-6 penalty per depth makes the selected set ancestor-closed.
  tree.select_dynamic_tree is the PyTorch reference.

Each level contains W one-token rows per request. Row b * W + w stores the input
ID, its parent's feedback, position p0 + d, sequence length p0 + d + 1 and
request-state index. The query offsets are [0, 1, ..., B * W]. The fused
kernels replace about 40 PyTorch operations per level and 60 for selection.
"""

import math
import os
import sys
import time

import torch

from vllm.triton_utils import tl, triton

NEG = -1.0e30  # host side
_NEG = tl.constexpr(NEG)  # the same value inside the kernels


@triton.jit
def _pick_topw(lp, dep, d, j, W: tl.constexpr, WP: tl.constexpr):
    """Slots of the W highest-lp candidates of depth d (ties: lowest slot)."""
    s = tl.where(dep == d, lp, _NEG)
    w = tl.arange(0, WP)
    sel = tl.zeros([WP], dtype=tl.int32)
    for i in tl.static_range(W):
        best = tl.argmax(s, 0).to(tl.int32)
        sel = tl.where(w == i, best, sel)
        s = tl.where(j == best, _NEG, s)
    return sel


@triton.jit
def _level_inputs(
    b,
    sel,
    tok_ptr,
    par_ptr,
    fb_ptr,
    fb0_ptr,
    hid_ptr,
    ids_ptr,
    pos_ptr,
    sl_ptr,
    idxm_ptr,
    qsl_ptr,
    req,
    p0,
    d,
    M,
    H,
    W: tl.constexpr,
    WP: tl.constexpr,
    HB: tl.constexpr,
):
    w = tl.arange(0, WP)
    wm = w < W
    rows = b * W + w
    t = tl.load(tok_ptr + b * M + sel, mask=wm, other=0)
    p = tl.load(par_ptr + b * M + sel, mask=wm, other=-1)
    tl.store(ids_ptr + rows, t.to(ids_ptr.dtype.element_ty), mask=wm)
    tl.store(pos_ptr + rows, (p0 + d).to(pos_ptr.dtype.element_ty), mask=wm)
    tl.store(sl_ptr + rows, (p0 + d + 1).to(sl_ptr.dtype.element_ty), mask=wm)
    tl.store(idxm_ptr + rows, req.to(idxm_ptr.dtype.element_ty), mask=wm)
    tl.store(qsl_ptr + rows + 1, (rows + 1).to(qsl_ptr.dtype.element_ty), mask=wm)
    if b == 0:
        tl.store(qsl_ptr, 0)
    for i in tl.static_range(W):
        pi = tl.sum(tl.where(w == i, p, 0), 0)
        for h0 in range(0, H, HB):
            hh = h0 + tl.arange(0, HB)
            hm = hh < H
            va = tl.load(
                fb_ptr + (b * M + tl.maximum(pi, 0)).to(tl.int64) * H + hh,
                mask=hm & (pi >= 0),
                other=0.0,
            )
            vb = tl.load(
                fb0_ptr + b.to(tl.int64) * H + hh, mask=hm & (pi < 0), other=0.0
            )
            tl.store(
                hid_ptr + (b * W + i).to(tl.int64) * H + hh,
                tl.where(pi >= 0, va, vb),
                mask=hm,
            )


@triton.jit
def _dyn_init_kernel(
    topk_ptr,
    topp_ptr,
    topk_stride,
    tok_ptr,
    lp_ptr,
    par_ptr,
    dep_ptr,
    rnk_ptr,
    sel_ptr,
    fb_ptr,
    fb0_ptr,
    hid_ptr,
    ids_ptr,
    pos_ptr,
    sl_ptr,
    idxm_ptr,
    qsl_ptr,
    p0_ptr,
    req_ptr,
    M,
    H,
    K: tl.constexpr,
    W: tl.constexpr,
    MP: tl.constexpr,
    WP: tl.constexpr,
    HB: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.arange(0, MP)
    jm = j < M
    first = j < K
    t = tl.load(topk_ptr + b * topk_stride + j, mask=first, other=0)
    log_probs = tl.where(
        first, tl.load(topp_ptr + b * topk_stride + j, mask=first, other=_NEG), _NEG
    )
    dep = tl.where(first, 1, 0)
    tl.store(tok_ptr + b * M + j, t.to(tok_ptr.dtype.element_ty), mask=jm)
    tl.store(lp_ptr + b * M + j, log_probs, mask=jm)
    tl.store(par_ptr + b * M + j, tl.full([MP], -1, tl.int32), mask=jm)
    tl.store(dep_ptr + b * M + j, dep, mask=jm)
    tl.store(rnk_ptr + b * M + j, tl.where(first, j, 0), mask=jm)
    sel = _pick_topw(log_probs, dep, 1, j, W, WP)
    w = tl.arange(0, WP)
    tl.store(sel_ptr + b * W + w, sel, mask=w < W)
    tl.debug_barrier()
    _level_inputs(
        b,
        sel,
        tok_ptr,
        par_ptr,
        fb_ptr,
        fb0_ptr,
        hid_ptr,
        ids_ptr,
        pos_ptr,
        sl_ptr,
        idxm_ptr,
        qsl_ptr,
        tl.load(req_ptr + b),
        tl.load(p0_ptr + b),
        1,
        M,
        H,
        W,
        WP,
        HB,
    )


@triton.jit(do_not_specialize=["d", "nxt"])
def _dyn_next_kernel(
    ctok_ptr,
    clp_ptr,
    c_stride,
    tok_ptr,
    lp_ptr,
    par_ptr,
    dep_ptr,
    rnk_ptr,
    sel_ptr,
    fb_ptr,
    fb0_ptr,
    hid_ptr,
    ids_ptr,
    pos_ptr,
    sl_ptr,
    idxm_ptr,
    qsl_ptr,
    p0_ptr,
    req_ptr,
    d,
    nxt,
    M,
    H,
    LAST: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    MP: tl.constexpr,
    WP: tl.constexpr,
    KP: tl.constexpr,
    HB: tl.constexpr,
):
    b = tl.program_id(0)
    w = tl.arange(0, WP)
    wm = w < W
    sel = tl.load(sel_ptr + b * W + w, mask=wm, other=0)
    base = tl.load(lp_ptr + b * M + sel, mask=wm, other=_NEG)
    k = tl.arange(0, KP)
    km = k < K
    for i in tl.static_range(W):
        si = tl.sum(tl.where(w == i, sel, 0), 0)
        li = tl.sum(tl.where(w == i, base, 0.0), 0)
        # the expanded node's feedback state (this level's output row b * W + i)
        for h0 in range(0, H, HB):
            hh = h0 + tl.arange(0, HB)
            hm = hh < H
            v = tl.load(hid_ptr + (b * W + i).to(tl.int64) * H + hh, mask=hm)
            tl.store(fb_ptr + (b * M + si).to(tl.int64) * H + hh, v, mask=hm)
        # its top-K children
        ct = tl.load(ctok_ptr + (b * W + i) * c_stride + k, mask=km, other=0)
        cl = tl.load(clp_ptr + (b * W + i) * c_stride + k, mask=km, other=0.0)
        slot = nxt + i * K + k
        tl.store(tok_ptr + b * M + slot, ct.to(tok_ptr.dtype.element_ty), mask=km)
        tl.store(lp_ptr + b * M + slot, li + cl, mask=km)
        tl.store(par_ptr + b * M + slot, tl.zeros([KP], dtype=tl.int32) + si, mask=km)
        tl.store(
            dep_ptr + b * M + slot, tl.zeros([KP], dtype=tl.int32) + d + 1, mask=km
        )
        tl.store(rnk_ptr + b * M + slot, k, mask=km)
    if not LAST:
        tl.debug_barrier()
        j = tl.arange(0, MP)
        jm = j < M
        lp = tl.load(lp_ptr + b * M + j, mask=jm, other=_NEG)
        dep = tl.load(dep_ptr + b * M + j, mask=jm, other=0)
        nsel = _pick_topw(lp, dep, d + 1, j, W, WP)
        tl.store(sel_ptr + b * W + w, nsel, mask=wm)
        _level_inputs(
            b,
            nsel,
            tok_ptr,
            par_ptr,
            fb_ptr,
            fb0_ptr,
            hid_ptr,
            ids_ptr,
            pos_ptr,
            sl_ptr,
            idxm_ptr,
            qsl_ptr,
            tl.load(req_ptr + b),
            tl.load(p0_ptr + b),
            d + 1,
            M,
            H,
            W,
            WP,
            HB,
        )


@triton.jit
def _onehot_gather(x, idx, VP: tl.constexpr):
    """x[idx] for register vectors x, idx of length VP (idx in [0, VP))."""
    jj = tl.arange(0, VP)
    return tl.sum(tl.where(jj[None, :] == idx[:, None], x[None, :], 0), 1)


@triton.jit
def _dyn_select_kernel(
    tok_ptr,
    lp_ptr,
    par_ptr,
    dep_ptr,
    rnk_ptr,
    req_ptr,
    out_tok_ptr,
    out_tok_stride,
    parent_ptr,
    depth_ptr,
    anc_ptr,
    children_ptr,
    M,
    theta_lp,
    nmin,
    stats_ptr,
    V: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    MP: tl.constexpr,
    VP: tl.constexpr,
    DP: tl.constexpr,
    CP: tl.constexpr,
    ADAPT: tl.constexpr,
):
    b = tl.program_id(0)
    req = tl.load(req_ptr + b).to(tl.int64)
    N: tl.constexpr = V - 1
    j = tl.arange(0, MP)
    jm = j < M
    lp = tl.load(lp_ptr + b * M + j, mask=jm, other=_NEG)
    dep = tl.load(dep_ptr + b * M + j, mask=jm, other=0)
    score = tl.where(jm & (dep > 0), lp - 1e-6 * dep.to(tl.float32), _NEG)
    i = tl.arange(0, VP)
    im = i < N
    ch = tl.zeros([VP], dtype=tl.int32)
    for t in tl.static_range(N):
        best = tl.argmax(score, 0).to(tl.int32)
        ch = tl.where(i == t, best, ch)
        score = tl.where(j == best, _NEG, score)
    cdep = tl.load(dep_ptr + b * M + ch, mask=im, other=0)
    cpar = tl.load(par_ptr + b * M + ch, mask=im, other=-1)
    ctok = tl.load(tok_ptr + b * M + ch, mask=im, other=0)
    if ADAPT:
        # q38 r21 adaptn: only the leading run of the greedy order with lp >= log(theta)
        # (at least nmin) are real nodes;
        # a prefix of the greedy order is ancestor closed (a child scores strictly below
        # its parent)
        clp = tl.load(lp_ptr + b * M + ch, mask=im, other=_NEG)
        first_below = tl.min(tl.where(im & (clp < theta_lp), i, N), 0)
        nreal = tl.minimum(tl.maximum(first_below, nmin), N)
        ir = i < nreal
        tl.atomic_add(stats_ptr, nreal.to(tl.int64))
        tl.atomic_add(stats_ptr + 1, 1)
    else:
        ir = im
    # depth-first key: sum over the root path of (rank + 1) * (K + 1)^(D - depth)
    key = tl.zeros([VP], dtype=tl.int64)
    cur = ch
    alive = ir
    for _s in tl.static_range(D):
        dd = tl.load(dep_ptr + b * M + cur, mask=alive, other=0)
        rr = tl.load(rnk_ptr + b * M + cur, mask=alive, other=0)
        pw = tl.full([VP], 1, tl.int64)
        for e in tl.static_range(D):
            pw = tl.where(e < D - dd, pw * (K + 1), pw)
        key += tl.where(alive, (rr + 1).to(tl.int64) * pw, 0)
        pp = tl.load(par_ptr + b * M + cur, mask=alive, other=-1)
        alive = alive & (pp >= 0)
        cur = tl.where(alive, pp, 0)
    key = tl.where(ir, key, 1 << 62)
    # node index of chosen candidate i = 1 + rank of its key
    node = 1 + tl.sum(((key[None, :] < key[:, None]) & ir[None, :]).to(tl.int32), 1)
    # parent as a chosen index (-1: child of the root) and as a node index (0: root)
    eq = (ch[None, :] == cpar[:, None]) & ir[None, :] & ir[:, None]
    has_p = tl.sum(eq.to(tl.int32), 1) > 0
    pidx = tl.where(has_p, tl.sum(tl.where(eq, i[None, :], 0), 1), -1)
    pnode = tl.where(has_p, tl.sum(tl.where(eq, node[None, :], 0), 1), 0)
    if ADAPT:
        # padding nodes nreal + 1 .. N: copies of node 1 (the root's first child: same
        # token, parent 0, depth 1), leaves
        # that no node lists as a child (never accepted) and no node has as an ancestor
        # (never attended / continued)
        tok1 = tl.sum(tl.where(ir & (node == 1), ctok, 0), 0)
        node = tl.where(ir, node, 1 + i)
        ctok = tl.where(ir, ctok, tok1)
        cdep = tl.where(ir, cdep, 1)
        pidx = tl.where(ir, pidx, -1)
        pnode = tl.where(ir, pnode, 0)
    # rows indexed by node n (0..V-1): token (n >= 1), parent, depth
    n = tl.arange(0, VP)
    at = (node[None, :] == n[:, None]) & im[None, :]  # [node n, chosen i]
    tok_row = tl.sum(tl.where(at, ctok[None, :], 0), 1)
    par_row = tl.where(n == 0, -1, tl.sum(tl.where(at, pnode[None, :], 0), 1))
    dep_row = tl.sum(tl.where(at, cdep[None, :], 0), 1)
    nm = n < V
    tl.store(
        out_tok_ptr + b * out_tok_stride + n - 1,
        tok_row.to(out_tok_ptr.dtype.element_ty),
        mask=nm & (n >= 1),
    )
    tl.store(parent_ptr + req * V + n, par_row, mask=nm)
    tl.store(depth_ptr + req * V + n, dep_row, mask=nm)
    # anc: per chosen i, the node of its ancestor at each depth (itself at its depth,
    # the root at 0)
    e = tl.arange(0, DP)
    tile = tl.where(e[None, :] == 0, 0, -1) + tl.zeros([VP, DP], dtype=tl.int32)
    cur = i
    alive = im
    for _s in tl.static_range(D):
        cdd = _onehot_gather(cdep, cur, VP)
        cnd = _onehot_gather(node, cur, VP)
        tile = tl.where(
            alive[:, None] & (e[None, :] == cdd[:, None]), cnd[:, None], tile
        )
        nxt = _onehot_gather(pidx, cur, VP)
        alive = alive & (nxt >= 0)
        cur = tl.where(alive, nxt, 0)
    dm = e < D + 1
    tl.store(
        anc_ptr + (req * V + node[:, None]) * (D + 1) + e[None, :],
        tile,
        mask=im[:, None] & dm[None, :],
    )
    tl.store(anc_ptr + (req * V + 0) * (D + 1) + e, tl.where(e == 0, 0, -1), mask=dm)
    # children: slot of chosen i under its parent = number of chosen siblings with a
    # smaller node index
    sib = (
        (pnode[None, :] == pnode[:, None])
        & (node[None, :] < node[:, None])
        & ir[None, :]
    )
    slot = tl.sum(sib.to(tl.int32), 1)
    c = tl.arange(0, CP)
    ctile = tl.full([VP, CP], -1, tl.int32)  # [node row, slot]
    for t in tl.static_range(N):
        pt = tl.sum(tl.where(i == t, pnode, 0), 0)
        st = tl.sum(tl.where(i == t, slot, 0), 0)
        nt = tl.sum(tl.where(i == t, node, 0), 0)
        rt = tl.sum(tl.where((i == t) & ir, 1, 0), 0) > 0
        ctile = tl.where((n[:, None] == pt) & (c[None, :] == st) & rt, nt, ctile)
    tl.store(
        children_ptr + (req * V + n[:, None]) * C + c[None, :],
        ctile,
        mask=nm[:, None] & (c < C)[None, :],
    )


@triton.jit
def _log_softmax_row(s, m):
    smax = tl.max(tl.where(m, s, _NEG), 0)
    return s - (smax + tl.log(tl.sum(tl.where(m, tl.exp(s - smax), 0.0), 0)))


@triton.jit
def _ddtree_build_kernel(
    cand_ptr,
    score_ptr,
    req_ptr,
    tok_ptr,
    lp_ptr,
    par_ptr,
    dep_ptr,
    rnk_ptr,
    cix_ptr,
    wsreq_ptr,
    M,
    D: tl.constexpr,
    K: tl.constexpr,
    KC: tl.constexpr,
    W: tl.constexpr,
    KP: tl.constexpr,
    MP: tl.constexpr,
):
    """Expand DFlash2 candidates with their cumulative log probabilities.

    q38 r20 DDTree over one DFlash2 block (draft_research_index: DFlash's dynamic draft
    tree, nodes chosen from the block drafter's per-position top-K by cumulative
    log-probability under a node budget). Request b: cand [D, K] = the drafter's top-K
    tokens per block position, score [D, K, K] = the candidate selector's edge scores
    (row p: the previous position's candidate p; position 0's rows condition on the
    anchor). log P(child c | parent p at position d) = log_softmax over the K candidates
    of score[d, p]. Fills the dynamic-tree workspace as dyn_init / dyn_next do (level 1:
    the root's KC most probable children; level d: the KC most probable children of each
    of the W most probable depth d - 1 nodes), so dyn_select then takes the N most
    probable nodes as an ancestor-closed tree.
    """
    b = tl.program_id(0)
    tl.store(wsreq_ptr + b, tl.load(req_ptr + b).to(tl.int64))
    k = tl.arange(0, KP)
    km = k < K
    j = tl.arange(0, MP)
    jm = j < M
    base_m = b * M
    tl.store(dep_ptr + base_m + j, 0, mask=jm)
    tl.store(lp_ptr + base_m + j, _NEG, mask=jm)
    # level 1: children of the root (the anchor)
    lsm = _log_softmax_row(
        tl.load(score_ptr + (b * D * K) * K + k, mask=km, other=_NEG), km
    )
    lsm = tl.where(km, lsm, _NEG)
    for i in tl.static_range(KC):
        best = tl.argmax(lsm, 0).to(tl.int32)
        v = tl.max(lsm, 0)
        tl.store(tok_ptr + base_m + i, tl.load(cand_ptr + (b * D) * K + best))
        tl.store(lp_ptr + base_m + i, v)
        tl.store(par_ptr + base_m + i, -1)
        tl.store(dep_ptr + base_m + i, tl.where(v > _NEG * 0.5, 1, 0))
        tl.store(rnk_ptr + base_m + i, i)
        tl.store(cix_ptr + base_m + i, best)
        lsm = tl.where(k == best, _NEG, lsm)
    for d in tl.static_range(2, D + 1):
        tl.debug_barrier()
        lp_all = tl.load(lp_ptr + base_m + j, mask=jm, other=_NEG)
        dep_all = tl.load(dep_ptr + base_m + j, mask=jm, other=0)
        # the W most probable depth d - 1 nodes (a level with fewer nodes leaves the
        # rest of its parents invalid)
        s = tl.where(dep_all == d - 1, lp_all, _NEG)
        base = KC + (d - 2) * W * KC
        for wi in tl.static_range(W):
            ps = tl.argmax(s, 0).to(tl.int32)
            p_lp = tl.max(s, 0)
            s = tl.where(j == ps, _NEG, s)
            p_cix = tl.load(cix_ptr + base_m + ps)
            ok = p_lp > _NEG * 0.5
            row = tl.load(
                score_ptr + ((b * D + d - 1) * K + p_cix) * K + k,
                mask=km & ok,
                other=_NEG,
            )
            lsm = tl.where(km, _log_softmax_row(row, km), _NEG)
            for i in tl.static_range(KC):
                best = tl.argmax(lsm, 0).to(tl.int32)
                v = tl.max(lsm, 0)
                slot = base + wi * KC + i
                tl.store(
                    tok_ptr + base_m + slot,
                    tl.load(cand_ptr + (b * D + d - 1) * K + best),
                )
                tl.store(lp_ptr + base_m + slot, tl.where(ok, p_lp + v, _NEG))
                tl.store(par_ptr + base_m + slot, ps)
                tl.store(dep_ptr + base_m + slot, tl.where(ok & (v > _NEG * 0.5), d, 0))
                tl.store(rnk_ptr + base_m + slot, i)
                tl.store(cix_ptr + base_m + slot, best)
                lsm = tl.where(k == best, _NEG, lsm)


class DynamicTreeWorkspace:
    """Persistent buffers of the fused dynamic-tree drafter."""

    def __init__(
        self,
        max_reqs: int,
        num_nodes: int,
        max_depth: int,
        width: int,
        k: int,
        hidden: int,
        hidden_dtype: torch.dtype,
        device,
    ):
        self.v, self.d, self.w, self.k, self.h = num_nodes, max_depth, width, k, hidden
        self.m = k + (max_depth - 1) * width * k
        i32 = dict(dtype=torch.int32, device=device)
        self.tok = torch.zeros(max_reqs, self.m, dtype=torch.int64, device=device)
        self.lp = torch.zeros(max_reqs, self.m, dtype=torch.float32, device=device)
        self.par = torch.zeros(max_reqs, self.m, **i32)
        self.dep = torch.zeros(max_reqs, self.m, **i32)
        self.rnk = torch.zeros(max_reqs, self.m, **i32)
        self.sel = torch.zeros(max_reqs, width, **i32)
        self.fb = torch.zeros(
            max_reqs, self.m, hidden, dtype=hidden_dtype, device=device
        )
        self.fb0 = torch.zeros(max_reqs, hidden, dtype=hidden_dtype, device=device)
        self.p0 = torch.zeros(max_reqs, dtype=torch.int64, device=device)
        self.req = torch.zeros(max_reqs, dtype=torch.int64, device=device)
        self.out_tok = torch.zeros(
            max_reqs, num_nodes - 1, dtype=torch.int64, device=device
        )
        # With adaptive selection, retain nodes with exp(lp) >= theta, subject
        # to Q38_ADAPTN_MIN (default 1). dyn_select fills the remaining slots
        # with copies of node 1.
        th = os.environ.get("Q38_ADAPTN_THETA", "")
        self.adapt = bool(th)
        self.adapt_theta_lp = math.log(float(th)) if th else 0.0
        self.adapt_min = max(
            1, min(num_nodes - 1, int(os.environ.get("Q38_ADAPTN_MIN", "1")))
        )
        self.adapt_stats = torch.zeros(
            2, dtype=torch.int64, device=device
        )  # sum of real nodes, trees
        self.adapt_calls = 0
        self.adapt_every = int(os.environ.get("Q38_ADAPTN_LOG_EVERY", "256"))

    def consts(self):
        return dict(
            MP=triton.next_power_of_2(self.m), WP=triton.next_power_of_2(self.w)
        )


def dyn_init(
    ws: DynamicTreeWorkspace, b: int, topk, topp, hid, ids, pos, sl, idxm, qsl
) -> None:
    assert hid.stride(0) == ws.h and topp.stride(0) == topk.stride(0)
    ws.fb0[:b].copy_(hid[:b])
    _dyn_init_kernel[(b,)](
        topk,
        topp,
        topk.stride(0),
        ws.tok,
        ws.lp,
        ws.par,
        ws.dep,
        ws.rnk,
        ws.sel,
        ws.fb,
        ws.fb0,
        hid,
        ids,
        pos,
        sl,
        idxm,
        qsl,
        ws.p0,
        ws.req,
        ws.m,
        ws.h,
        K=ws.k,
        W=ws.w,
        HB=1024,
        **ws.consts(),
    )


def dyn_next(
    ws: DynamicTreeWorkspace, b: int, d: int, ctok, clp, hid, ids, pos, sl, idxm, qsl
) -> None:
    assert hid.stride(0) == ws.h and clp.stride(0) == ctok.stride(0)
    nxt = ws.k + (d - 1) * ws.w * ws.k
    _dyn_next_kernel[(b,)](
        ctok,
        clp,
        ctok.stride(0),
        ws.tok,
        ws.lp,
        ws.par,
        ws.dep,
        ws.rnk,
        ws.sel,
        ws.fb,
        ws.fb0,
        hid,
        ids,
        pos,
        sl,
        idxm,
        qsl,
        ws.p0,
        ws.req,
        d,
        nxt,
        ws.m,
        ws.h,
        LAST=d + 1 >= ws.d,
        K=ws.k,
        W=ws.w,
        KP=triton.next_power_of_2(ws.k),
        HB=1024,
        **ws.consts(),
    )


def ddtree_build(
    ws: DynamicTreeWorkspace,
    b: int,
    cand: torch.Tensor,
    score: torch.Tensor,
    req: torch.Tensor,
    cix: torch.Tensor,
) -> None:
    """Fill the workspace for the first b requests of a DFlash2 block.

    cand [>= b, D, K] stores int64 candidate tokens and score [>= b, D, K, K]
    stores fp32 edge scores. req holds request-state indices and cix [>= b, ws.m]
    supplies int32 scratch. Each expanded node has ws.k children (<= K) and
    each level has width ws.w. dyn_select chooses the final tree.
    """
    D, K = cand.shape[1], cand.shape[2]
    assert (
        ws.d == D
        and ws.k <= K
        and score.shape[1:] == (D, K, K)
        and cand.is_contiguous()
        and score.is_contiguous()
    )
    _ddtree_build_kernel[(b,)](
        cand,
        score,
        req,
        ws.tok,
        ws.lp,
        ws.par,
        ws.dep,
        ws.rnk,
        cix,
        ws.req,
        ws.m,
        D=D,
        K=K,
        KC=ws.k,
        W=ws.w,
        KP=triton.next_power_of_2(K),
        MP=triton.next_power_of_2(ws.m),
    )


def dyn_select(ws: DynamicTreeWorkspace, b: int, topo, out_tok=None) -> None:
    """Write the selected draft tokens and per-request topology.

    Tokens occupy out_tok[:b, :N] (default ws.out_tok). The topology fields
    parent, depth, anc and children use rows ws.req[:b].
    """
    v, d = ws.v, ws.d
    c = topo.children.shape[-1]
    out = ws.out_tok if out_tok is None else out_tok
    adapt = getattr(ws, "adapt", False)
    _dyn_select_kernel[(b,)](
        ws.tok,
        ws.lp,
        ws.par,
        ws.dep,
        ws.rnk,
        ws.req,
        out,
        out.stride(0),
        topo.parent,
        topo.depth,
        topo.anc,
        topo.children,
        ws.m,
        ws.adapt_theta_lp if adapt else 0.0,
        ws.adapt_min if adapt else 0,
        ws.adapt_stats if adapt else ws.req,
        V=v,
        D=d,
        C=c,
        K=ws.k,
        MP=triton.next_power_of_2(ws.m),
        VP=triton.next_power_of_2(v),
        DP=triton.next_power_of_2(d + 1),
        CP=triton.next_power_of_2(c),
        ADAPT=adapt,
    )
    if adapt and ws.adapt_every > 0:
        ws.adapt_calls += 1
        if ws.adapt_calls % ws.adapt_every == 0:
            s, n = ws.adapt_stats.tolist()
            print(
                f"[q38 adaptn] t={time.time():.3f} calls={ws.adapt_calls} "
                f"trees={n} real={s}",
                file=sys.stderr,
                flush=True,
            )
