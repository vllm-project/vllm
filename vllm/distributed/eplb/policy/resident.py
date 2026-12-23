# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm-start expert placement from resident weights and active hosts."""

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, EplbStats


@dataclass(slots=True)
class ResidentStats(EplbStats):
    """Logical load history, active slots, tile sizes and split protection."""

    active: torch.Tensor
    plan_m: tuple[int, ...]
    protect: tuple[bool, ...]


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
        )
        return torch.cat((torch.from_numpy(slots), torch.from_numpy(active)), dim=1)


def _seed(x, prev, active, m, protect, ranks):
    def shares(u):
        # Even one occupied tile costs a tile on each host.
        return (u + 1) // 2, max(int(u > 0), u // 2)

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
            a, b = shares(u)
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

    # With balanced primaries and no splits, leave the spares dormant.
    if count == 0 and second.max() < 0 and space.min() == space.max():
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
                        _, b = shares(work[t, e])
                        cost += norm[t] * bg[t, r] * b
                    if cost < best_cost:
                        best_cost, dst = cost, r
            if dst < 0 and phase < 2:
                continue
            if dst < 0:
                # All free slots are on the source, as can happen at startup.
                # A full rank must hold an expert absent from this rank.
                here = np.zeros(experts, dtype=np.bool_)
                for j in range(col):
                    if rank[j] == src:
                        here[ids[j]] = True
                move = -1
                for j in range(col):
                    if not here[ids[j]]:
                        move = j
                        if resident[ids[j], src]:
                            break
                dst = rank[move]
                rank[move] = src
                bg[:, src] += work[:, move]
                bg[:, dst] -= work[:, move]
                space[src] -= 1
            else:
                space[dst] -= 1
            for t in range(steps):
                u = work[t, e]
                a, b = shares(u)
                bg[t, src] += a - u
                bg[t, dst] += b
                # The lower rank receives the remainder in the swap Gram.
                work[t, e], work[t, col] = (a, b) if src < dst else (b, a)
            ids[col], rank[col] = e, dst
            chosen[i] = -1
            col += 1
    for r in range(ranks):
        for _ in range(space[r]):
            ids[col], rank[col] = -1, r
            col += 1
    return ids, rank, work


def _place(gram, price, ids, rank, prev, ranks):
    n = len(ids)
    wanted = np.zeros((ranks, n), dtype=np.bool_)
    cost = np.zeros((ranks, n), dtype=np.float32)
    for i, r in enumerate(rank):
        if ids[i] >= 0:
            wanted[r, ids[i]] = True
        gram[i, i] = 0
        cost[r] += gram[i]

    # Each swap preserves rank capacity. Subtract the mutual interaction
    # counted in both moves and forbid colocating copies of one expert.
    move = np.empty_like(cost)
    for _ in range(n // 2):
        for i, e in enumerate(ids):
            for r in range(ranks):
                if r == rank[i] or (e >= 0 and wanted[r, e]):
                    move[r, i] = np.inf
                else:
                    move[r, i] = cost[r, i] - cost[rank[i], i]
        best = -max(price, 1e-7)
        left = right = -1
        for i in range(n):
            for j in range(i + 1, n):
                delta = move[rank[j], i] + move[rank[i], j] - np.float32(2) * gram[i, j]
                if delta < best:
                    best, left, right = delta, i, j
        if left < 0:
            break
        a, b = rank[left], rank[right]
        if ids[left] >= 0:
            wanted[a, ids[left]], wanted[b, ids[left]] = False, True
        if ids[right] >= 0:
            wanted[b, ids[right]], wanted[a, ids[right]] = False, True
        change = gram[right] - gram[left]
        cost[a] += change
        cost[b] -= change
        rank[left], rank[right] = b, a

    # Keep local matches (including dormant weights), then fill holes in ID order.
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


@cache
def _kernels():
    # Import Numba only in the resident planner process.
    from numba import njit

    compile_kernel = njit(cache=True, nogil=True)
    return compile_kernel(_seed), compile_kernel(_place)


def solve_resident(
    history: np.ndarray,
    prev: np.ndarray,
    active: np.ndarray,
    plan_m: tuple[int, ...],
    protect: tuple[bool, ...],
    num_ranks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Plan resident slots from global logical [step, layer, expert] counts."""
    seed, place = _kernels()
    out, live = np.empty_like(prev), np.empty_like(active)
    for layer in range(len(prev)):
        m = int(plan_m[layer])
        x = np.ascontiguousarray(history[:, layer])
        ids, rank, work = seed(
            x, prev[layer], active[layer], m, protect[layer], num_ranks
        )
        w = work.astype(np.float32)
        w *= m
        w /= np.sqrt(np.maximum(1, w.sum(1, keepdims=True)))
        price = (w.mean(1) ** 2).sum()
        w -= w.mean(1, keepdims=True)
        out[layer], live[layer] = place(
            w.T @ w, float(price), ids, rank, prev[layer], num_ranks
        )
    return out, live
