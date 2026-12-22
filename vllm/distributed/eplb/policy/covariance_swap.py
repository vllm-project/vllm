# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def swap_experts(
    gram: np.ndarray,
    cost: np.ndarray,
    rank: np.ndarray,
    max_swaps: int,
    threshold: float,
    ids: np.ndarray | None = None,
) -> np.ndarray:
    """Cache the best swap per pair of ranks and invalidate only affected pairs."""
    n, ranks = cost.shape
    capacity = n // ranks
    members = np.argsort(rank).reshape(ranks, capacity)
    position = np.empty(n, dtype=np.int64)
    for r in range(ranks):
        for p in range(capacity):
            position[members[r, p]] = p
    if ids is not None:
        present = np.zeros((n, ranks), dtype=np.bool_)
        gains = np.empty(n, dtype=np.float32)
        for i, e in enumerate(ids):
            if e >= 0:
                present[e, rank[i]] = True

    deltas = np.empty((ranks, ranks), dtype=np.float64)
    pairs = np.empty((ranks, ranks), dtype=np.int64)
    changed_a = changed_b = -1
    for step in range(max_swaps):
        best = threshold
        winner = -1
        for a in range(ranks):
            for b in range(a + 1, ranks):
                if (
                    step == 0
                    or a in (changed_a, changed_b)
                    or b in (changed_a, changed_b)
                ):
                    candidate = threshold
                    pair = -1
                    if ids is not None:
                        for j in members[b]:
                            e = ids[j]
                            gains[j] = (
                                np.inf
                                if e >= 0 and present[e, a]
                                else cost[j, a] - cost[j, b]
                            )
                    for i in members[a]:
                        if ids is not None:
                            e = ids[i]
                            if e >= 0 and present[e, b]:
                                continue
                        gain_i = cost[i, b] - cost[i, a]
                        for j in members[b]:
                            gain_j = (
                                cost[j, a] - cost[j, b] if ids is None else gains[j]
                            )
                            delta = gain_i + gain_j - np.float32(2) * gram[i, j]
                            if ids is not None and delta > candidate:
                                continue
                            # Match argmin on the original symmetric row-major matrix.
                            key = min(i, j) * n + max(i, j)
                            if delta < candidate or (delta == candidate and key < pair):
                                candidate, pair = delta, key
                    deltas[a, b], pairs[a, b] = candidate, pair
                value, key = deltas[a, b], pairs[a, b]
                if value < best or (value == best and key < winner):
                    best, winner = value, key
        if winner < 0:
            break

        i, j = divmod(winner, n)
        changed_a, changed_b = rank[i], rank[j]
        if ids is not None:
            for e in (ids[i], ids[j]):
                if e >= 0:
                    present[e, changed_a] = not present[e, changed_a]
                    present[e, changed_b] = not present[e, changed_b]
        members[changed_a, position[i]] = j
        members[changed_b, position[j]] = i
        position[i], position[j] = position[j], position[i]
        rank[i], rank[j] = changed_b, changed_a
        for k in range(n):
            diff = gram[k, j] - gram[k, i]
            cost[k, changed_a] += diff
            cost[k, changed_b] -= diff
    return rank
