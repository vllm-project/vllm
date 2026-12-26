# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental ("sticky") EPLB placement: rebalance from the current placement with a bounded number of expert moves.

vLLM's default policy re-packs every layer from scratch (replicate heaviest, then LPT packing), so almost every
expert changes GPU at every rearrangement (measured in replay: 22.4 of 23 slots per rank per layer at EP40), i.e. the
whole expert set (~22 GB per rank at EP72) crosses NVLink each time. This keeps experts where they are and only
  1. recomputes replica counts (same greedy as the default policy: next replica to the max load per replica),
  2. keeps up to that many of each expert's current slots, places the missing replicas (heaviest per-replica load
     first) on the least-loaded rank that has a freed slot and does not host the expert yet,
  3. swaps pairs of slots between the busiest rank and the least-loaded ranks while that lowers the busiest rank's
     load, up to `budget` moves (a swap is 2 moves).
Pure numpy; phy2log arrays as vLLM's (layers x physical slots, slot p on rank p // slots_per_rank).
"""
import heapq

import numpy as np


def replica_counts(w, P):
    E = w.shape[0]
    cnt = np.ones(E, np.int64)
    h = [(-w[e], e) for e in range(E)]
    heapq.heapify(h)
    for _ in range(P - E):
        v, e = heapq.heappop(h)
        cnt[e] += 1
        heapq.heappush(h, (-w[e] / cnt[e], e))
    return cnt


def sticky_layer(w, old, R, budget):
    P = old.shape[0]
    S = P // R
    E = w.shape[0]
    w = w.astype(np.float64) + 1e-9
    cnt = replica_counts(w, P)
    val = w / cnt                                       # load carried by each replica of e
    new = np.full(P, -1, np.int64)
    kept = np.zeros(E, np.int64)
    for p in range(P):
        e = old[p]
        if 0 <= e < E and kept[e] < cnt[e]:
            new[p] = e
            kept[e] += 1
    load = np.zeros(R)
    host = [set() for _ in range(R)]
    for p in range(P):
        if new[p] >= 0:
            load[p // S] += val[new[p]]
            host[p // S].add(new[p])
    free = [[p for p in range(r * S, (r + 1) * S) if new[p] < 0] for r in range(R)]
    items = sorted(((val[e], e) for e in range(E) for _ in range(cnt[e] - kept[e])), reverse=True)
    moves = 0
    for v, e in items:
        cands = [r for r in range(R) if free[r] and e not in host[r]] or [r for r in range(R) if free[r]]
        r = min(cands, key=lambda x: load[x])
        p = free[r].pop()
        new[p] = e
        load[r] += v
        host[r].add(e)
        moves += 1
    # pairwise swaps: busiest rank vs the least-loaded ranks (vectorized per rank pair)
    while moves + 2 <= budget:
        a = int(np.argmax(load))
        sa = np.arange(a * S, (a + 1) * S)
        xa = new[sa]
        best = None
        for b in np.argsort(load)[: max(1, R // 4)]:
            if b == a:
                continue
            sb = np.arange(b * S, (b + 1) * S)
            yb = new[sb]
            d = val[xa][:, None] - val[yb][None, :]
            ok = (d > 0) & ~np.isin(xa, yb)[:, None] & ~np.isin(yb, xa)[None, :]
            if not ok.any():
                continue
            nm = np.where(ok, np.maximum(load[a] - d, load[b] + d), np.inf)
            k = int(np.argmin(nm))
            if nm.flat[k] < load[a] - 1e-12 and (best is None or nm.flat[k] < best[0]):
                best = (nm.flat[k], int(sa[k // S]), int(sb[k % S]), int(b))
        if best is None:
            break
        _, pa, pb, b = best
        x, y = new[pa], new[pb]
        d = val[x] - val[y]
        new[pa], new[pb] = y, x
        load[a] -= d
        load[b] += d
        moves += 2
    return new, moves


def sticky_rebalance(weight, old_phy2log, num_ranks, budget_frac=0.1):
    """weight [L, E], old_phy2log [L, P] -> (phy2log [L, P], moves per layer). budget = budget_frac * P moves."""
    L, P = old_phy2log.shape
    budget = int(budget_frac * P) if budget_frac < 1e9 else 10 ** 9
    out = np.empty_like(old_phy2log)
    mv = np.zeros(L, np.int64)
    for l in range(L):
        out[l], mv[l] = sticky_layer(weight[l], old_phy2log[l], num_ranks, budget)
    return out, mv


# [Kimi K3] begin pf lane: parent-side resolution of the sticky knobs.
# Called by EplbState.rearrange in the
# inference process once per policy invocation (profile path included), so the
# count covers the profile call and the async calls with one
# in-process counter. SA plans async rearrangements in a child process
# (policy_process.py); a module-global counter there would restart at 0 and shift
# the VLLM_EPLB_STICKY_AFTER schedule by one call.
# VLLM_EPLB_STICKY=<budget>: sticky move budget (fraction of physical slots/layer).
# VLLM_EPLB_STICKY_AFTER=<n>: default re-pack for the first n policy calls.
# K31_EPLB_STICKY_LATE=<budget>: budget from the second sticky call on.
# K31_EPLB_MIN_TOKENS=<n>: keep the placement when the window holds fewer than n
# token-experts per MoE layer; such calls do not count.
def k31_resolve_policy_call(calls, load_window, old_map_shape, num_replicas):
    """Return (calls, fields) where fields are the EplbStats k31_* values.

    `calls` is the caller's running count; `load_window` is the (layers, experts)
    global load window (any device), read only when K31_EPLB_MIN_TOKENS is set.
    """
    import os

    sticky = os.environ.get("VLLM_EPLB_STICKY", "")
    after_env = os.environ.get("VLLM_EPLB_STICKY_AFTER", "")
    min_tokens = float(os.environ.get("K31_EPLB_MIN_TOKENS", "0") or 0)
    if not sticky and not after_env and min_tokens <= 0:
        return calls, {}
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    layers = int(load_window.shape[0])
    if (
        min_tokens > 0
        and layers > 0
        and tuple(old_map_shape) == (layers, num_replicas)
    ):
        per_layer = float(load_window.sum().item()) / layers
        if per_layer < min_tokens:
            logger.info(
                "EPLB policy call skipped: window %.0f token-experts/layer < "
                "K31_EPLB_MIN_TOKENS %.0f (placement kept)",
                per_layer,
                min_tokens,
            )
            return calls, {"k31_policy_call": calls, "k31_keep": True}
    calls += 1
    after = int(after_env or 0)
    if sticky and calls <= after:
        sticky = ""
    late = os.environ.get("K31_EPLB_STICKY_LATE", "")
    if sticky and late and calls > after + 1:
        sticky = late
    if after_env:
        logger.info(
            "EPLB policy call %d: %s",
            calls,
            f"sticky {sticky}" if sticky else "default re-pack",
        )
    return calls, {"k31_policy_call": calls, "k31_sticky": sticky}


# [Kimi K3] end pf lane
