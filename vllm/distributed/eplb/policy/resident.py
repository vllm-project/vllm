# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm-start covariance placement from resident weights and active hosts."""

import numpy as np
from numba import njit

from .covariance_swap import swap_experts


@njit(cache=True, inline="always")
def _shares(u):
    # Even one occupied tile costs a tile on each host.
    return (u + 1) // 2, max(int(u > 0), u // 2)


@njit(cache=True, nogil=True)
def _seed(x, prev, active, m, protect, ranks):
    steps, experts = x.shape
    size = len(prev)
    capacity = size // ranks
    ids = np.arange(size, dtype=np.int64)
    rank = np.full(size, -1, dtype=np.int64)
    second = np.full(experts, -1, dtype=np.int64)
    resident = np.zeros((experts, ranks), dtype=np.bool_)
    space = np.full(ranks, capacity, dtype=np.int64)
    for p, e in enumerate(prev):
        r = p // capacity
        resident[e, r] = True
        if active[p]:
            if rank[e] == -1:
                rank[e] = r
                space[r] -= 1
            else:
                second[e] = r

    work = np.zeros((steps, size), dtype=np.int32)
    bg = np.zeros((steps, ranks), dtype=np.int32)
    norm = np.empty(steps)
    gain = np.zeros(experts)
    price = 0.0
    for t in range(steps):
        total = 0
        for e in range(experts):
            n = x[t, e]
            u = (n + m - 1) // m
            work[t, e] = u
            total += u
            bg[t, rank[e]] += u
        if protect:
            continue
        norm[t] = m / max(1, total)
        price += m * total / (experts * experts)
        for e in range(experts):
            u = work[t, e]
            a, b = _shares(u)
            gain[e] += norm[t] * (
                (u * u - a * a - b * b) * 0.5 - (total - u) * (a + b - u) / ranks
            )

    reusable = resident.sum(axis=1) > 1
    chosen = np.empty(size - experts, dtype=np.int64)
    count = 0
    for i in range(len(chosen)):
        best = -1
        top = max(price, 1e-7)
        for e, score in enumerate(gain):
            if score > top or (
                best >= 0 and score == top and reusable[e] and not reusable[best]
            ):
                best, top = e, score
        if best < 0:
            break
        chosen[i] = best
        count += 1
        gain[best] = 0

    # Balanced single-copy layers use the original E-column swap problem.
    if count == 0 and second.max() < 0 and space.min() == (size - experts) // ranks:
        return ids[:experts], rank[:experts], work[:, :experts]

    # Reserve all active matches, then dormant ones, before assigning new rows.
    col = experts
    for phase in range(3):
        for i in range(count):
            e = chosen[i]
            if e < 0:
                continue
            src = rank[e]
            dst = second[e]
            if phase:
                best_cost = np.inf
                for r in range(ranks):
                    if r == src or not space[r] or (phase == 1 and not resident[e, r]):
                        continue
                    cost = 0.0
                    for t in range(steps):
                        _, b = _shares(work[t, e])
                        cost += norm[t] * bg[t, r] * b
                    if cost < best_cost:
                        best_cost, dst = cost, r
            if dst < 0:
                continue
            for t in range(steps):
                u = work[t, e]
                a, b = _shares(u)
                bg[t, src] += a - u
                bg[t, dst] += b
                # The lower rank receives the remainder in the swap Gram.
                work[t, e], work[t, col] = (a, b) if src < dst else (b, a)
            ids[col], rank[col] = e, dst
            space[dst] -= 1
            chosen[i] = -1
            col += 1
    for r in range(ranks):
        for _ in range(space[r]):
            ids[col], rank[col] = -1, r
            col += 1
    return ids, rank, work


@njit(cache=True, nogil=True)
def _place(gram, price, ids, rank, prev, ranks):
    n = len(ids)
    cost = np.zeros((ranks, n), dtype=np.float32)
    for i, r in enumerate(rank):
        gram[i, i] = 0
        for j in range(n):
            cost[r, j] += gram[i, j]
    swap_experts(gram, cost.T, rank, n // 2, min(-price, -1e-7), ids)

    # Keep local matches (including dormant weights), then fill holes in ID order.
    wanted = np.zeros((ranks, n), dtype=np.bool_)
    for i, e in enumerate(ids):
        if e >= 0:
            wanted[rank[i], e] = True
    capacity = len(prev) // ranks
    out, live = prev.copy(), np.empty(len(prev), dtype=np.bool_)
    for p, e in enumerate(prev):
        r = p // capacity
        live[p] = wanted[r, e]
        wanted[r, e] = False
    for r in range(ranks):
        p = r * capacity
        for e in range(n):
            if wanted[r, e]:
                while live[p]:
                    p += 1
                out[p], live[p] = e, True
    return out, live


def solve_resident(
    history: np.ndarray,
    prev: np.ndarray,
    active: np.ndarray,
    plan_m: tuple[int, ...],
    protect: tuple[bool, ...],
    num_ranks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan resident slots from global logical [step, layer, expert] counts."""
    out, live = np.empty_like(prev), np.empty_like(active)
    for layer in range(len(prev)):
        m = int(plan_m[layer])
        x = np.ascontiguousarray(history[:, layer])
        ids, rank, work = _seed(
            x, prev[layer], active[layer], m, protect[layer], num_ranks
        )
        w = work.astype(np.float32)
        w *= m
        w /= np.sqrt(np.maximum(1, w.sum(1, keepdims=True)))
        price = (w.mean(1) ** 2).sum()
        w -= w.mean(1, keepdims=True)
        out[layer], live[layer] = _place(
            w.T @ w, float(price), ids, rank, prev[layer], num_ranks
        )
    return out, live
