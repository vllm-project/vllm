# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-objective LPT expert placement with incremental re-placement.

Per layer, the expert load of decode steps and that of prefill-carrying steps
(`PhasedEplbStats`) are two objectives, each normalised to sum 1; a GPU's cost
is the larger of its two loads. A layer whose largest cost exceeds
`full_replan_imbalance` times the balanced load `1 / num_gpus` (the mean of
the costs underrates it when the two objectives peak on different GPUs) is
planned from scratch (replicas to the largest peak per-replica shares, then
vector LPT), its GPU blocks matched to the old ones; any other layer moves at
most `max_moved_replicas_per_layer` replicas by greedy swaps and replica
retargets that lower a smooth max of the GPU costs. The result is kept only if
the imbalance of the decode and the prefill load, each step kind counted as
its own set of layers, drops by `min_improvement`. All GPUs form one pool (no
group / node hierarchy).
"""

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, EplbStats, PhasedEplbStats
from .default import DefaultEplbPolicy

_SMOOTH_MAX_POWER = 8
_RETARGET_HOT_EXPERTS = 16


def _gpu_loads(V: np.ndarray, row: np.ndarray, num_gpus: int) -> np.ndarray:
    """`[G, K]` objective loads of the GPUs under placement `row`."""
    nrep = np.bincount(row, minlength=V.shape[1])
    per_slot = V[:, row] / nrep[row]
    return per_slot.reshape(V.shape[0], num_gpus, -1).sum(2).T


def _relocate_for(
    e: int,
    w: np.ndarray,
    V: np.ndarray,
    nrep: np.ndarray,
    held: list[set[int]],
    load: np.ndarray,
    slots_per_gpu: int,
) -> None:
    """Free a slot for `e` on a full GPU by moving one of its experts to an
    underfilled GPU, updating `held` and `load` in place."""
    # Every underfilled GPU already holds `e`. Since `nrep[e] <= num_gpus`,
    # some full GPU lacks `e`, and each underfilled GPU holds `e` plus at
    # most `slots_per_gpu - 2` other experts; relocating one absent expert
    # from a full GPU to an underfilled GPU always frees a valid slot.
    num_gpus = len(held)
    free_gpus = [g for g in range(num_gpus) if len(held[g]) < slots_per_gpu]
    best_free: dict[int, tuple[int, np.ndarray, float, float] | None] = {}
    best_move: tuple[int, int, int, np.ndarray] | None = None
    best_move_key = None
    for g_full in range(num_gpus):
        if e in held[g_full]:
            continue
        for x in sorted(held[g_full]):
            if x not in best_free:
                wx = V[:, x] / nrep[x]
                target = None
                target_key = None
                for g_free in free_gpus:
                    if x not in held[g_free]:
                        lf = load[g_free] + wx
                        f_key = (float(lf.max()), float(lf.sum()))
                        if target_key is None or f_key < target_key:
                            target = (g_free, wx, f_key[0], f_key[1])
                            target_key = f_key
                best_free[x] = target
            found = best_free[x]
            if found is None:
                continue
            g_free, wx, free_max, free_sum = found
            new_full = load[g_full] - wx + w
            full_max, full_sum = float(new_full.max()), float(new_full.sum())
            m_key = (
                max(full_max, free_max),
                full_max + free_max,
                full_sum + free_sum,
            )
            if best_move_key is None or m_key < best_move_key:
                best_move = (g_full, x, g_free, wx)
                best_move_key = m_key
    assert best_move is not None
    g_full, x, g_free, wx = best_move
    held[g_full].remove(x)
    held[g_full].add(e)
    load[g_full] = load[g_full] - wx + w
    held[g_free].add(x)
    load[g_free] += wx


def _plan_layer(V: np.ndarray, num_slots: int, num_gpus: int) -> np.ndarray:
    """Placement row of one layer from scratch (replicas, then vector LPT)."""
    num_experts = V.shape[1]
    peak = V.max(0)
    nrep = np.ones(num_experts, dtype=np.int64)
    for _ in range(num_slots - num_experts):
        share = np.where(nrep < num_gpus, peak / nrep, -1.0)
        nrep[int(np.argmax(share))] += 1
    slots_per_gpu = num_slots // num_gpus
    order = sorted(
        (-peak[e] / nrep[e], e) for e in range(num_experts) for _ in range(nrep[e])
    )
    num_obj = V.shape[0]
    W = V / nrep
    load = np.zeros((num_gpus, num_obj))
    held: list[set[int]] = [set() for _ in range(num_gpus)]
    held_mask = np.zeros((num_gpus, num_experts), dtype=bool)
    counts = np.zeros(num_gpus, dtype=np.int64)
    load0 = load[:, 0] if num_obj >= 1 else None
    load1 = load[:, 1] if num_obj == 2 else None

    for _, e in order:
        w = W[:, e]
        avail = (counts < slots_per_gpu) & (~held_mask[:, e])
        if avail.any():
            if num_obj == 2:
                c0 = load0 + w[0]
                c1 = load1 + w[1]
                cmax = np.maximum(c0, c1)
                cmax_masked = cmax.copy()
                cmax_masked[~avail] = np.inf
                best = int(np.argmin(cmax_masked))
                tied = avail & (cmax == cmax_masked[best])
                if int(tied.sum()) > 1:
                    csum = c0 + c1
                    csum[~tied] = np.inf
                    best = int(np.argmin(csum))
            elif num_obj == 1:
                c0 = load0 + w[0]
                c0[~avail] = np.inf
                best = int(np.argmin(c0))
            else:
                cand = load + w
                cmax = cand.max(1)
                cmax_masked = cmax.copy()
                cmax_masked[~avail] = np.inf
                best = int(np.argmin(cmax_masked))
                tied = avail & (cmax == cmax_masked[best])
                if int(tied.sum()) > 1:
                    csum = cand.sum(1)
                    csum[~tied] = np.inf
                    best = int(np.argmin(csum))
            held[best].add(e)
            held_mask[best, e] = True
            counts[best] += 1
            load[best] += w
        else:
            _relocate_for(e, w, V, nrep, held, load, slots_per_gpu)
            held_mask.fill(False)
            for g, h in enumerate(held):
                counts[g] = len(h)
                if h:
                    held_mask[g, list(h)] = True
    return np.array([e for h in held for e in sorted(h)], dtype=np.int64)


def _match_gpus(row: np.ndarray, old_row: np.ndarray, num_gpus: int) -> np.ndarray:
    """Permute the GPU blocks of `row` so that many replicas keep their GPU
    (greedy max-overlap matching); the balance does not change."""
    spg = len(row) // num_gpus
    if (len(row) > 0 and row.min() < 0) or (len(old_row) > 0 and old_row.min() < 0):
        raise ValueError("Expert indices in row and old_row must be non-negative.")
    n = int(max(row.max(), old_row.max())) + 1
    gpu_ids = np.repeat(np.arange(num_gpus, dtype=np.int64), spg)
    new_c = np.zeros((num_gpus, n), dtype=np.int64)
    np.add.at(new_c, (gpu_ids, row), 1)
    old_c = np.zeros((num_gpus, n), dtype=np.int64)
    np.add.at(old_c, (gpu_ids, old_row), 1)
    if new_c.size > 0 and new_c.max() <= 1 and old_c.max() <= 1:
        # For binary per-GPU indicators, min(a, b) == a * b, so BLAS matmul
        # computes exact overlap without allocating a 3D [G, G, E] array.
        overlap = np.rint(new_c.astype(np.float64) @ old_c.astype(np.float64).T).astype(
            np.int64
        )
    else:
        overlap = np.minimum(new_c[:, None, :], old_c[None, :, :]).sum(2)
    out = np.empty_like(row)
    free_new = [True] * num_gpus
    free_old = [True] * num_gpus
    remaining = num_gpus
    for flat in np.argsort(-overlap, axis=None, kind="stable"):
        a, b = divmod(int(flat), num_gpus)
        if free_new[a] and free_old[b]:
            out[b * spg : (b + 1) * spg] = row[a * spg : (a + 1) * spg]
            free_new[a] = False
            free_old[b] = False
            remaining -= 1
            if remaining == 0:
                break
    return out


def _best_swap(V, row, loads, gpu, num_gpus):
    """Best swap of a replica on the busiest GPU with one elsewhere:
    (change of the smooth max, (slot a, slot b))."""
    p = _SMOOTH_MAX_POWER
    nrep = np.bincount(row, minlength=V.shape[1])
    cost = loads.max(1)
    h = int(np.argmax(cost))
    a_slots = np.flatnonzero(gpu == h)
    b_slots = np.flatnonzero(gpu != h)
    w_a = (V[:, row[a_slots]] / nrep[row[a_slots]]).T
    w_b = (V[:, row[b_slots]] / nrep[row[b_slots]]).T
    g_b = gpu[b_slots]
    # Elementwise max over the (few) objectives: much faster than a max
    # reduction along a length-K last axis.
    new_h = np.maximum.reduce(
        [loads[h, k] - w_a[:, k, None] + w_b[None, :, k] for k in range(V.shape[0])]
    )
    new_g = np.maximum.reduce(
        [
            loads[g_b, k][None] - w_b[None, :, k] + w_a[:, k, None]
            for k in range(V.shape[0])
        ]
    )
    delta = new_h**p + new_g**p - cost[h] ** p - (cost[g_b] ** p)[None]
    on_gpu = np.zeros((num_gpus, V.shape[1]), dtype=bool)
    on_gpu[gpu, row] = True
    e_a, e_b = row[a_slots][:, None], row[b_slots][None]
    invalid = (e_a == e_b) | on_gpu[h][e_b] | on_gpu[g_b[None], e_a]
    delta = np.where(invalid, np.inf, delta)
    i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
    return float(delta[i, j]), (int(a_slots[i]), int(b_slots[j]))


def _best_retarget(V, row, loads, gpu, num_gpus):
    """Best change of a redundant replica into a replica of a hot expert:
    (change of the smooth max, (slot, new expert))."""
    p = _SMOOTH_MAX_POWER
    num_experts = V.shape[1]
    nrep = np.bincount(row, minlength=num_experts)
    slots = np.flatnonzero(nrep[row] >= 2)
    share = (V / np.maximum(nrep, 1)).max(0)
    hot = np.argsort(-share)[:_RETARGET_HOT_EXPERTS]
    hot = hot[nrep[hot] < num_gpus]
    if len(slots) == 0 or len(hot) == 0:
        return np.inf, None
    on_gpu = np.zeros((num_experts, num_gpus))
    np.add.at(on_gpu, (row, gpu), 1.0)
    s = np.repeat(slots, len(hot))
    y = np.tile(hot, len(slots))
    x, r = row[s], gpu[s]
    ok = (y != x) & (on_gpu[y, r] == 0)
    s, y, x, r = s[ok], y[ok], x[ok], r[ok]
    if len(s) == 0:
        return np.inf, None
    vx, vy = V[:, x].T, V[:, y].T
    nx, ny = nrep[x][:, None], nrep[y][:, None]
    dx = vx / (nx - 1) - vx / nx
    dy = vy / (ny + 1) - vy / ny
    dr = vy / (ny + 1) - vx / (nx - 1)
    idx = np.arange(len(s))
    og_x = on_gpu[x]
    og_y = on_gpu[y]
    # Reduce max across objectives in 2D instead of materializing a 3D [N, G, K] tensor.
    new_max: np.ndarray | None = None
    for k in range(V.shape[0]):
        nk = loads[None, :, k] + og_x * dx[:, k : k + 1] + og_y * dy[:, k : k + 1]
        nk[idx, r] += dr[:, k]
        if new_max is None:
            new_max = nk
        else:
            np.maximum(new_max, nk, out=new_max)
    assert new_max is not None
    delta = (new_max**p).sum(1) - (loads.max(1) ** p).sum()
    best = int(np.argmin(delta))
    return float(delta[best]), (int(s[best]), int(y[best]))


def _improve_layer(V, row, num_gpus, budget, eps=1e-4):
    """Greedy swaps / retargets on one layer's placement row, moving at most
    `budget` replicas."""
    row = row.copy()
    gpu = np.arange(len(row)) // (len(row) // num_gpus)
    moved = 0
    while moved < budget:
        loads = _gpu_loads(V, row, num_gpus)
        total = float((loads.max(1) ** _SMOOTH_MAX_POWER).sum())
        swap = _best_swap(V, row, loads, gpu, num_gpus) if budget - moved >= 2 else None
        retarget = _best_retarget(V, row, loads, gpu, num_gpus)
        options = [(retarget[0], "retarget", retarget[1])]
        if swap is not None:
            options.append((swap[0] / 2, "swap", swap[1]))
        gain, kind, op = min(options, key=lambda t: t[0])
        if op is None or not gain < -eps * total:
            break
        if kind == "swap":
            a, b = op
            row[a], row[b] = row[b], row[a]
            moved += 2
        else:
            slot, expert = op
            row[slot] = expert
            moved += 1
    return row


def _summed_imbalance(load: np.ndarray, p2l: np.ndarray, num_gpus: int) -> float:
    """Sum over layers of the max GPU load / sum of the mean GPU load."""
    nrep = np.stack([np.bincount(r, minlength=load.shape[1]) for r in p2l])
    per_slot = np.take_along_axis(load, p2l, 1) / np.take_along_axis(nrep, p2l, 1)
    per_gpu = per_slot.reshape(p2l.shape[0], num_gpus, -1).sum(2)
    mean = per_gpu.mean(1).sum()
    return float(per_gpu.max(1).sum() / mean) if mean > 0 else 1.0


class Lpt2dEplbPolicy(AbstractEplbPolicy):
    """Two-objective (decode / prefill) LPT placement with incremental moves."""

    needs_prefill_load = True
    gates_itself = True

    full_replan_imbalance: float = 1.3
    """A layer whose decode or prefill imbalance exceeds this is planned from
    scratch."""
    max_moved_replicas_per_layer: int = 8
    """Replicas an incremental re-placement may move per layer."""
    min_improvement: float = 0.01
    """Relative drop of the decode-and-prefill imbalance a new placement must
    reach."""

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = stats.global_expert_load_window.double().cpu().numpy()
        prefill = np.zeros_like(total)
        if isinstance(stats, PhasedEplbStats):
            prefill = stats.prefill_expert_load_window.double().cpu().numpy()
        decode = np.maximum(total - prefill, 0.0)
        num_layers, num_experts = total.shape
        num_slots, num_gpus = stats.num_replicas, stats.num_gpus
        if (
            num_slots % num_gpus
            or not num_experts <= num_slots <= num_gpus * num_experts
        ):
            raise ValueError(
                f"lpt_2d needs {num_experts} <= replicas ({num_slots}) <= "
                f"{num_gpus} * experts, split evenly over {num_gpus} GPUs"
            )
        old = None
        if old_global_expert_indices is not None:
            old = old_global_expert_indices.cpu().numpy().astype(np.int64)
            if old.shape != (num_layers, num_slots) or (old < 0).any():
                old = None

        rows = []
        for layer in range(num_layers):
            loads = [v / v.sum() for v in (decode[layer], prefill[layer]) if v.sum()]
            prev = None if old is None else old[layer]
            if not loads:
                fallback = np.arange(num_slots, dtype=np.int64) % num_experts
                rows.append(fallback if prev is None else prev)
                continue
            V = np.stack(loads)
            if prev is None:
                rows.append(_plan_layer(V, num_slots, num_gpus))
                continue
            cost = _gpu_loads(V, prev, num_gpus).max(1)
            if cost.max() * num_gpus > self.full_replan_imbalance:
                new = _plan_layer(V, num_slots, num_gpus)
                rows.append(_match_gpus(new, prev, num_gpus))
            else:
                budget = self.max_moved_replicas_per_layer
                rows.append(_improve_layer(V, prev, num_gpus, budget))
        new_map = np.stack(rows)
        if old is not None:
            new_map = DefaultEplbPolicy.preserve_intragpu_slots(new_map, num_gpus, old)
            # Decode and prefill steps each wait for their own busiest rank.
            phases = np.concatenate([decode, prefill])
            before = _summed_imbalance(phases, np.vstack([old, old]), num_gpus)
            after = _summed_imbalance(phases, np.vstack([new_map, new_map]), num_gpus)
            if before <= 0 or (before - after) / before < self.min_improvement:
                new_map = old
        return torch.from_numpy(new_map)
