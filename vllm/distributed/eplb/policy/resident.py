# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm-start expert placement from resident weights and active hosts."""

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, EplbStats

_PRIMARY_M = 16
_MIN_TILE_GAIN = 1
_MIN_FULL_STEPS = 32
_MAX_INT16_TILES = 8191


@dataclass(slots=True)
class ResidentStats(EplbStats):
    active: torch.Tensor
    plan_m: tuple[int, ...]
    protect: tuple[bool, ...]
    lag0: tuple[bool, ...] = ()
    full_routes: int = 0
    primary_m: int = _PRIMARY_M


class ResidentEplbPolicy(AbstractEplbPolicy):
    gates_itself = True

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pack slots and active bits side by side for the policy process."""
        assert isinstance(stats, ResidentStats)
        assert old_global_expert_indices is not None
        slots, active = solve_resident(
            stats.global_expert_load_window.numpy(),
            old_global_expert_indices.numpy(),
            stats.active.numpy(),
            stats.plan_m,
            stats.protect,
            stats.num_gpus,
            stats.lag0,
            stats.full_routes,
            stats.primary_m,
        )
        return torch.cat((torch.from_numpy(slots), torch.from_numpy(active)), dim=1)


def primary_mask(experts: int, size: int, ranks: int) -> np.ndarray:
    width, extra = divmod(experts, ranks)
    widths = width + (np.arange(ranks) < extra)
    return (np.arange(size // ranks) < widths[:, None]).ravel()


def _place(gram, price, prev, hosts, ranks):
    n = len(prev)
    rank = np.empty(n, dtype=np.int64)
    rank[prev] = hosts
    # Fill each rank's slice backwards from its exclusive end.
    offsets = np.zeros(ranks + 1, dtype=np.int64)
    for r in rank:
        offsets[r] += 1
    offsets = offsets.cumsum()
    members = np.empty_like(rank)
    position = np.empty_like(rank)
    cost = np.zeros((ranks, n), dtype=np.float32)
    for i, r in enumerate(rank):
        offsets[r] -= 1
        position[i] = offsets[r]
        members[position[i]] = i
        gram[i, i] = 0
        cost[r] += gram[i]

    # Only pairs touching a swapped rank change their costs or membership.
    dirty = np.ones(ranks, dtype=np.bool_)
    deltas = np.empty((ranks, ranks), dtype=np.float64)
    pairs = np.empty((ranks, ranks), dtype=np.int64)
    cutoff = -max(price, 1e-7)

    def best_pair(a, b):
        candidate, pair = cutoff, -1
        for i in members[offsets[a] : offsets[a + 1]]:
            gain_i = cost[b, i] - cost[a, i]
            for j in members[offsets[b] : offsets[b + 1]]:
                gain_j = cost[a, j] - cost[b, j]
                delta = gain_i + gain_j - np.float32(2) * gram[i, j]
                if delta <= candidate:
                    # Break ties in expert order. The -1 sentinel excludes cutoff ties.
                    key = min(i, j) * n + max(i, j)
                    if delta < candidate or key < pair:
                        candidate, pair = delta, key
        return candidate, pair

    for _ in range(n // 2):
        best, winner = cutoff, -1
        for a in range(ranks):
            for b in range(a + 1, ranks):
                if dirty[a] or dirty[b]:
                    deltas[a, b], pairs[a, b] = best_pair(a, b)
                candidate, pair = deltas[a, b], pairs[a, b]
                if candidate < best or (candidate == best and pair < winner):
                    best, winner = candidate, pair
        if winner < 0:
            break
        left, right = divmod(winner, n)
        a, b = rank[left], rank[right]
        change = gram[right] - gram[left]
        cost[a] += change
        cost[b] -= change
        dirty[:] = False
        dirty[a] = dirty[b] = True
        members[position[left]], members[position[right]] = right, left
        position[left], position[right] = position[right], position[left]
        rank[left], rank[right] = b, a

    # Keep matching rows and fill only the vacated slots, in expert ID order.
    out = prev.copy()
    wanted = rank.copy()
    for i, e in enumerate(prev):
        if rank[e] == hosts[i]:
            wanted[e] = -1
        else:
            out[i] = -1
    for r in range(ranks):
        p = 0
        for e in range(n):
            if wanted[e] == r:
                while hosts[p] != r or out[p] >= 0:
                    p += 1
                out[p] = e
    return out, rank


def _split_gain(x, m, ranks):
    # Splitting one tile costs a second tile. Larger loads conserve tiles.
    u = (x + m - 1) // m
    total = u.sum(1, keepdims=True)
    gain = np.where(u == 1, -0.5 - (total - u) / ranks, (u // 2) * ((u + 1) // 2))
    return (gain / np.maximum(1, total)).sum(0) - total.sum() / x.shape[1] ** 2


def _spares(prev, active, out, live, rank, ranks, chosen, load):
    capacity = len(prev) // ranks
    spare = np.flatnonzero(~live)
    bg = np.bincount(rank, weights=load, minlength=ranks)
    # Reserve active matches, then dormant matches, before evicting any row.
    for phase in range(3):
        for i, e in enumerate(chosen):
            if e < 0:
                continue
            src = rank[e]
            dst = free = -1
            for p in spare:
                r = p // capacity
                if live[p]:
                    continue
                if r == src:
                    free = p
                    continue
                if phase < 2:
                    if prev[p] == e and active[p] == (phase == 0):
                        dst = p
                        break
                elif dst < 0 or (bg[r], (r - src) % ranks) < (
                    bg[dst // capacity],
                    (dst // capacity - src) % ranks,
                ):
                    dst = p
            if phase == 2 and dst < 0 and free >= 0:
                # Only the source has room. Move a spare, never a primary.
                for p in spare:
                    if p // capacity != src and rank[out[p]] != src:
                        if out[p] != prev[p]:
                            dst = p
                            break
                        if dst < 0 or not active[p]:
                            dst = p
                if dst >= 0:
                    out[free], live[free] = out[dst], True
                    bg[src] += load[out[dst]] / 2
                    bg[dst // capacity] -= load[out[dst]] / 2
            if dst < 0:
                continue
            out[dst], live[dst] = e, True
            bg[src] -= load[e] / 2
            bg[dst // capacity] += load[e] / 2
            chosen[i] = -1

    # A primary may have moved onto a cached copy's rank. Keep a displaced
    # local weight in that dormant slot instead of fetching a new one.
    for p in spare:
        r = p // capacity
        rows = slice(r * capacity, (r + 1) * capacity)
        if not live[p] and np.count_nonzero(out[rows] == out[p]) > 1:
            for e in prev[rows]:
                if e not in out[rows]:
                    out[p] = e
                    break


def _marginal(x, rank, prev, live, m, ranks):
    steps, ne = x.shape
    capacity = len(prev) // ranks
    K = len(prev) - ne
    room = np.zeros(ranks, np.int64)
    resident = np.zeros((ne, ranks), np.bool_)
    for i, e in enumerate(prev):
        r = i // capacity
        room[r] += not live[i]
        resident[e, r] = True

    weights = np.zeros(ne, np.int64)
    rows = np.empty(steps, np.int64)
    base = np.zeros((ranks, steps), np.int32)
    peak = np.zeros(steps, np.int32)
    nonempty = 0
    for t in range(steps):
        total = 0
        for e in range(ne):
            tiles = (x[t, e] + m - 1) // m
            base[rank[e], t] += tiles
            weights[e] += tiles
            total += tiles
        # Leave room for both seeded shares and the signed sweep arithmetic.
        if total > _MAX_INT16_TILES:
            empty = np.empty(0, np.int64)
            return empty, empty, False
        if total:
            rows[nonempty] = t
            nonempty += 1
            for r in range(ranks):
                peak[t] = max(peak[t], base[r, t])

    ns = min(ne, K + ranks)
    short = np.argsort(-weights, kind="mergesort")[:ns]
    # Fixed-width strips let LLVM vectorize independent history rows.
    blocks = (nonempty + 63) // 64
    u = np.zeros((ns, blocks, 64), np.int16)
    sa = np.zeros_like(u)
    sb = np.zeros_like(u)
    seed = np.zeros((ranks, blocks, 64), np.int16)
    top = np.zeros((blocks, 64), np.int16)
    for i in range(nonempty):
        t = rows[i]
        b, j = divmod(i, 64)
        top[b, j] = peak[t]
        for r in range(ranks):
            seed[r, b, j] = base[r, t]
        for s in range(ns):
            z = x[t, short[s]]
            u[s, b, j] = (z + m - 1) // m
            sa[s, b, j] = (z + 2 * m - 1) // (2 * m)
            sb[s, b, j] = (z + 2 * m - 2) // (2 * m)

    def split(load, s, src, dst):
        lo, hi = min(src, dst), max(src, dst)
        for b in range(blocks):
            for j in range(64):
                load[src, b, j] -= u[s, b, j]
                load[lo, b, j] += sa[s, b, j]
                load[hi, b, j] += sb[s, b, j]

    ids = np.empty(K, np.int64)
    targets = np.empty(K, np.int64)
    chosen = np.zeros(ns, np.bool_)
    edges = np.empty((K, 3), np.int64)
    load = np.empty_like(seed)
    a = np.empty((K, blocks, 64), np.int16)
    peaks = np.empty_like(top)
    current = top.sum()
    steps_taken = 0
    for k in range(min(K, ns)):
        best, winner, host, keep = current, -1, -1, False
        for s in range(ns):
            if chosen[s]:
                continue
            e = short[s]
            src = rank[e]
            # Insert the trial among frozen winners in logical expert order.
            pos = 0
            for j in range(k):
                f = ids[j]
                pos += short[f] < e
                ix = j + int(short[f] > e)
                a0, a1 = rank[short[f]], targets[j]
                edges[ix, 0] = f
                edges[ix, 1], edges[ix, 2] = min(a0, a1), max(a0, a1)
            for r in range(ranks):
                if not room[r] or r == src:
                    continue
                edges[pos, 0] = s
                edges[pos, 1], edges[pos, 2] = min(src, r), max(src, r)
                for v in range(ranks):
                    for b in range(blocks):
                        for j in range(64):
                            load[v, b, j] = seed[v, b, j]
                split(load, s, src, r)
                for sweep in range(2):
                    for i in range(k + 1):
                        f, lo, hi = edges[i, 0], edges[i, 1], edges[i, 2]
                        for b in range(blocks):
                            for j in range(64):
                                z = u[f, b, j]
                                old_a = sa[f, b, j] if sweep == 0 else a[i, b, j]
                                old_b = sb[f, b, j] if sweep == 0 else z - old_a
                                left = np.int16(load[lo, b, j] - old_a)
                                right = np.int16(load[hi, b, j] - old_b)
                                half = np.int16(z + right - left + 1) >> 1
                                v = min(z, max(np.int16(0), np.int16(half)))
                                a[i, b, j] = v
                                load[lo, b, j] = left + v
                                load[hi, b, j] = right + z - v
                for b in range(blocks):
                    for j in range(64):
                        peaks[b, j] = load[0, b, j]
                for v in range(1, ranks):
                    for b in range(blocks):
                        for j in range(64):
                            peaks[b, j] = max(peaks[b, j], load[v, b, j])
                res = 0
                for b in range(blocks):
                    for j in range(64):
                        p, c = top[b, j], peaks[b, j]
                        res += c if p - c >= _MIN_TILE_GAIN else p
                cached = resident[e, r]
                if res < best or (winner >= 0 and res == best and cached and not keep):
                    best, winner, host, keep = res, s, r, cached
                    insert = pos
        if winner < 0:
            break
        current = best
        chosen[winner] = True
        room[host] -= 1
        split(seed, winner, rank[short[winner]], host)
        for j in range(k, insert, -1):
            ids[j], targets[j] = ids[j - 1], targets[j - 1]
        ids[insert], targets[insert] = winner, host
        steps_taken += 1
    return short[ids[:steps_taken]], targets[:steps_taken], True


def _install(prev, out, live, ids, dst, ranks):
    capacity = len(prev) // ranks
    # Reserve matches before evicting any other weight on the destination.
    for match in (True, False):
        for i, e in enumerate(ids):
            start = dst[i] * capacity
            p = -1
            for j in range(start, start + capacity):
                if live[j] and out[j] == e:
                    p = -1
                    break
                if not live[j] and p < 0 and (not match or prev[j] == e):
                    p = j
            if p >= 0:
                out[p], live[p] = e, True

    for p in np.flatnonzero(~live):
        start = p // capacity * capacity
        rows = out[start : start + capacity]
        if np.count_nonzero(rows == out[p]) > 1:
            for e in prev[start : start + capacity]:
                if e not in rows:
                    out[p] = e
                    break


@cache
def _kernels():
    from numba import njit

    compile_kernel = njit(cache=True, nogil=True)
    return tuple(map(compile_kernel, (_place, _spares, _marginal, _install)))


def solve_resident(
    history: np.ndarray,
    prev: np.ndarray,
    active: np.ndarray,
    plan_m: tuple[int, ...],
    protect: tuple[bool, ...],
    num_ranks: int,
    lag0: tuple[bool, ...] = (),
    full_routes: int = 0,
    primary_m: int = _PRIMARY_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan resident slots from global logical [step, layer, expert] counts."""
    place, spares, marginal, install = _kernels()
    experts, size = history.shape[-1], prev.shape[1]
    prefix = primary_mask(experts, size, num_ranks)
    hosts = np.flatnonzero(prefix) // (size // num_ranks)
    loads = torch.from_numpy(history)
    if primary_m == 1:
        tiles = loads.float()
    else:
        tiles = torch.where(loads > 0, 2 + (loads - 1) // primary_m, 0).float()
    totals = tiles.sum(-1)
    tiles.mul_(totals.clamp_min(1).rsqrt().unsqueeze(-1))
    weights = tiles.transpose(0, 1).contiguous()
    gram = weights.transpose(1, 2).bmm(weights)
    gram *= (num_ranks**2 / totals.sum(0).clamp_min(1))[:, None, None]
    grams = ((gram + gram.mT) * 0.5).numpy()
    steps = (totals > 0).sum(0).clamp_min(1).tolist()
    out, live = prev.copy(), np.broadcast_to(prefix, prev.shape).copy()
    for layer in range(len(prev)):
        x = np.ascontiguousarray(history[:, layer], dtype=np.int32)
        # A flat modulo layout has no previous primary permutation.
        old = prev[layer, prefix] if active[layer, prefix].all() else np.arange(experts)
        price = num_ranks * (1.0 / (experts * math.sqrt(steps[layer])))
        out[layer, prefix], rank = place(grams[layer], price, old, hosts, num_ranks)
        if size == experts:
            continue
        if (
            layer < len(lag0)
            and lag0[layer]
            and not protect[layer]
            and full_routes > 0
            and np.count_nonzero(x.sum(1) >= full_routes) >= _MIN_FULL_STEPS
        ):
            ids, dsts, ok = marginal(
                x, rank, prev[layer], live[layer], plan_m[layer], num_ranks
            )
            if ok:
                install(prev[layer], out[layer], live[layer], ids, dsts, num_ranks)
                continue
        chosen = np.empty(0, dtype=np.int64)
        if not protect[layer]:
            gain = _split_gain(x, plan_m[layer], num_ranks)
            chosen = np.argsort(-gain, kind="stable")[: size - experts]
            chosen = chosen[gain[chosen] > 0]
        spares(
            prev[layer],
            active[layer],
            out[layer],
            live[layer],
            rank,
            num_ranks,
            chosen,
            x.sum(0),
        )
    # An empty window supplies no evidence to deactivate resident replicas.
    return (out, live) if history.any() else (prev, active)
