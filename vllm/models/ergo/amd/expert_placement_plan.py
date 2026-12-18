# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static expert placement planner for Ergo's
`kernel_config.amd_kernels.ergo_expert_placement`. CPU only; not used at
runtime.

Input: the routed-expert counts of a serving run, the
`expert_counts_rank<r>_<chunk>.npz` files that
`kernel_config.amd_kernels.ergo_expert_counts=<dir>` writes (the ranks' files
of a chunk are summed, the chunks concatenated), or any `.npz` with
`counts [S, L, E]` (routed tokens per checkpoint expert in each of `S` steps
for the MoE layers `layer_ids [L]`). Output: an
`EPLBConfig.initial_placement` plan without redundant slots, i.e. per layer a
permutation `phys2log [E]`: expert id `j` runs checkpoint expert
`phys2log[j]` on EP rank `j // (E / ep_size)`.

Each expert-parallel MoE layer waits for its most loaded rank, so per layer
the planner minimises the sum over the steps of the largest per-rank token
count:

1. Greedy: experts by descending mean load, each to the least loaded rank
   with a free slot.
2. Local search: random pairs of experts on different ranks are swapped when
   that lowers the objective (`--iters`, fixed `--seed`).
3. Experts within a rank are sorted by checkpoint id.

The first `--train-frac` of the steps fit the plan; the rest are reported as
held out (max-rank load over the mean rank load, 1.0 is perfect balance).

Usage:
    python -m vllm.models.ergo.amd.expert_placement_plan \\
        --counts <dir or npz> [...] --ep-size 8 --out plan.npz
"""

import argparse
import glob
import os
import re

import numpy as np

from vllm.distributed.eplb.initial_placement import check_row


def rank_loads(counts: np.ndarray, rank_of: np.ndarray, ranks: int) -> np.ndarray:
    """`[S, ranks]` routed tokens per rank of one layer's `counts [S, E]`."""
    out = np.zeros((counts.shape[0], ranks), dtype=np.int64)
    for r in range(ranks):
        out[:, r] = counts[:, rank_of == r].sum(axis=1)
    return out


def imbalance(counts: np.ndarray, rank_of: np.ndarray, ranks: int) -> float:
    """Sum over the steps of the max-rank load, over the mean-rank load."""
    total = counts.sum()
    if total == 0:
        return 1.0
    return float(rank_loads(counts, rank_of, ranks).max(axis=1).sum() * ranks / total)


def plan_layer(
    counts: np.ndarray, ranks: int, iters: int, rng: np.random.Generator
) -> np.ndarray:
    """One layer's `phys2log [E]` from its training `counts [S, E]`."""
    n = counts.shape[1]
    if n % ranks:
        raise ValueError(f"{n} experts do not split over {ranks} ranks")
    per_rank = n // ranks
    mean = counts.mean(axis=0)
    rank_of = np.full(n, -1)
    filled = np.zeros(ranks, dtype=np.int64)
    load = np.zeros(ranks)
    for x in np.argsort(-mean, kind="stable"):
        r = min(
            (r for r in range(ranks) if filled[r] < per_rank),
            key=lambda r: (load[r], r),
        )
        rank_of[x] = r
        filled[r] += 1
        load[r] += mean[x]
    loads = rank_loads(counts, rank_of, ranks)
    cost = loads.max(axis=1).sum()
    for _ in range(iters):
        x1, x2 = rng.integers(0, n, 2)
        r1, r2 = rank_of[x1], rank_of[x2]
        if r1 == r2:
            continue
        d = counts[:, x2] - counts[:, x1]
        old1, old2 = loads[:, r1].copy(), loads[:, r2].copy()
        loads[:, r1] += d
        loads[:, r2] -= d
        new = loads.max(axis=1).sum()
        if new < cost:
            cost = new
            rank_of[x1], rank_of[x2] = r2, r1
        else:
            loads[:, r1], loads[:, r2] = old1, old2
    return np.array(
        [x for r in range(ranks) for x in np.flatnonzero(rank_of == r)],
        dtype=np.int32,
    )


def make_plan(
    counts: np.ndarray,
    ranks: int,
    train_frac: float = 0.7,
    iters: int = 30000,
    seed: int = 0,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """`phys2log [L, E]` for `counts [S, L, E]`, and per layer the held-out
    and training imbalance of checkpoint order and of the plan."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 3:
        raise ValueError(f"counts must be [steps, layers, experts], got {counts.shape}")
    s, n_layers, n = counts.shape
    n_train = max(1, int(s * train_frac))
    rng = np.random.default_rng(seed)
    linear = np.arange(n) // (n // ranks)
    plan = np.zeros((n_layers, n), dtype=np.int32)
    report = []
    for li in range(n_layers):
        train, held = counts[:n_train, li], counts[n_train:, li]
        row = plan_layer(train, ranks, iters, rng)
        check_row(row, n, ranks, f"layer index {li}")
        plan[li] = row
        rank_of = np.empty(n, dtype=np.int64)
        rank_of[row] = np.arange(n) // (n // ranks)
        test = held if len(held) else train
        report.append(
            (
                imbalance(train, linear, ranks),
                imbalance(train, rank_of, ranks),
                imbalance(test, linear, ranks),
                imbalance(test, rank_of, ranks),
            )
        )
    return plan, report


def load_counts(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """`counts [S, L, E]` and `layer_ids [L]` of the given files or
    directories (their `expert_counts_rank*_*.npz`): the ranks' files of a
    chunk are summed, the chunks and other files concatenated in order."""
    groups: dict[tuple[str, str], list[str]] = {}
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "expert_counts_rank*_*.npz")))
            if not found:
                raise FileNotFoundError(f"no expert_counts_rank*_*.npz in {p}")
            for f in found:
                m = re.search(r"_rank\d+_(\d+)\.npz$", f)
                assert m is not None, f
                groups.setdefault((p, m.group(1)), []).append(f)
        else:
            groups[(p, "")] = [p]
    parts, layer_ids = [], None
    for key in sorted(groups):
        total = None
        for f in groups[key]:
            with np.load(f, allow_pickle=False) as z:
                c, ids = z["counts"].astype(np.int64), z["layer_ids"].astype(np.int64)
            if c.ndim == 2:  # [L, E]: one step
                c = c[None]
            if c.ndim != 3 or c.shape[1] != len(ids):
                raise ValueError(f"{f}: counts {c.shape} vs layer_ids {ids.shape}")
            if layer_ids is None:
                layer_ids = ids
            elif not np.array_equal(layer_ids, ids):
                raise ValueError(f"{f}: other layer_ids than the first file")
            if total is not None and total.shape != c.shape:
                raise ValueError(f"{f}: {c.shape} steps differ from its other ranks")
            total = c if total is None else total + c
        parts.append(total)
    assert layer_ids is not None
    return np.concatenate(parts), layer_ids


def write_plan(path: str, plan: np.ndarray, layer_ids: np.ndarray, ep_size: int):
    """Save `plan [L, E]` as an `EPLBConfig.initial_placement` file."""
    np.savez_compressed(
        path,
        phys2log=plan.astype(np.int16),
        layer_ids=np.asarray(layer_ids, dtype=np.int64),
        world_size=np.int64(ep_size),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--counts", required=True, nargs="+", help="dirs or npz files")
    ap.add_argument("--ep-size", type=int, default=8)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    counts, layer_ids = load_counts(a.counts)
    print(
        f"{counts.shape[0]} steps, {len(layer_ids)} layers, {counts.shape[2]} experts"
    )
    plan, report = make_plan(counts, a.ep_size, a.train_frac, a.iters, a.seed)
    print("layer  train: checkpoint plan | held out: checkpoint plan")
    for lid, (tl, tp, hl, hp) in zip(layer_ids, report, strict=True):
        print(f"{lid:5d}   {tl:.3f} {tp:.3f} | {hl:.3f} {hp:.3f}")
    m = np.mean(report, axis=0)
    print(f"mean    {m[0]:.3f} {m[1]:.3f} | {m[2]:.3f} {m[3]:.3f}")
    write_plan(a.out, plan, layer_ids, a.ep_size)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
