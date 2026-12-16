# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time covariance placement of routed experts.

Correlates experts by their positive responses to all centered router rows,
then minimizes intra-rank variance `sum_r ||sum_{i in r} z_i||^2` (`kK=0`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit

from vllm.distributed.eplb.initial_placement import EpDispersionSpec, EpWeightPlan
from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger

logger = init_logger(__name__)

_NUM_RESTARTS = 4


def _gram_to_correlation(gram: np.ndarray) -> np.ndarray:
    gram = gram.astype(np.float64)
    g = 0.5 * (gram + gram.T)
    diag = np.sqrt(np.maximum(np.diag(g), 1e-12))
    corr = g / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return corr


def _compute_probe_grams(
    gates: list[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """Center ReLU responses to unit router directions across all layers."""
    n_layers = len(gates)
    num_experts, hidden_size = gates[0].shape
    weights = torch.empty(
        (n_layers, num_experts, hidden_size), device=device, dtype=torch.float32
    )
    for target, gate in zip(weights, gates):
        target.copy_(gate)
    weights -= weights.mean(dim=1, keepdim=True)
    if n_layers == 1:
        weights *= math.sqrt(hidden_size) / weights.norm().clamp_min(1e-9)
        return weights @ weights.transpose(1, 2)

    weights /= weights.norm(dim=2, keepdim=True).clamp_min(1e-9)
    directions = weights.flatten(0, 1)
    out = weights.new_empty((n_layers, num_experts, num_experts))
    for li, u in enumerate(weights):
        # One E x (L * E) workspace instead of a full (L * E)^2 matrix.
        response = (u @ directions.T).relu_()
        response -= response.mean(dim=1, keepdim=True)
        torch.mm(response, response.T, out=out[li])
        del response
    return out


@njit(cache=True, nogil=True)
def _solve_trial(
    g: np.ndarray,
    order: np.ndarray,
    rank_perm: np.ndarray,
    caps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse the candidate scan and argmin without allocating per-expert arrays."""
    n = len(order)
    home = np.empty(n, dtype=np.int32)
    cost = np.zeros((len(caps), n), dtype=np.float64)
    counts = np.zeros(len(caps), dtype=np.int32)
    for i in order:
        best = np.inf
        rank = -1
        for r in rank_perm:
            if counts[r] < caps[r] and cost[r, i] < best:
                rank, best = r, cost[r, i]
        if rank < 0:
            raise ValueError("No available rank with finite cost.")
        home[i] = rank
        counts[rank] += 1
        for j in range(n):
            cost[rank, j] += g[i, j]

    for _ in range(20):
        improved = False
        for i in range(n):
            a = home[i]
            best_delta = -1e-10
            partner = -1
            for j in range(n):
                b = home[j]
                if a == b:
                    continue
                old = (cost[a, i] - g[i, i]) + (cost[b, j] - g[j, j])
                new = (cost[b, i] - g[i, j]) + (cost[a, j] - g[i, j])
                if new - old < best_delta:
                    best_delta, partner = new - old, j
            if partner >= 0:
                b = home[partner]
                home[i], home[partner] = b, a
                for j in range(n):
                    diff = g[partner, j] - g[i, j]
                    cost[a, j] += diff
                    cost[b, j] -= diff
                improved = True
        if not improved:
            break
    return home, cost


def _solve_layer(gram: np.ndarray, ep_size: int, layer_id: int) -> np.ndarray:
    """Assign experts to linear EP slots by balanced greedy search and 2-opt."""
    g = _gram_to_correlation(gram)
    num_experts = len(g)
    base, extra = divmod(num_experts, ep_size)
    caps = np.full(ep_size, base, dtype=np.int32)
    caps[:extra] += 1

    g_off = g.copy()
    np.fill_diagonal(g_off, 0.0)
    row_score = np.sqrt(np.sum(np.maximum(g_off, 0.0) ** 2, axis=1)) + 0.25 * np.diag(g)
    std_rs = max(float(row_score.std()), 1e-9)

    rng = np.random.default_rng(10007 + layer_id * 97)
    idx_all = np.arange(num_experts)
    best_home = np.zeros(num_experts, dtype=np.int32)
    best_obj = float("inf")

    for trial in range(_NUM_RESTARTS):
        if trial == 0:
            order = np.argsort(-row_score, kind="mergesort")
            rank_perm = np.array(
                [(layer_id + r) % ep_size for r in range(ep_size)],
                dtype=np.int32,
            )
        elif trial == _NUM_RESTARTS - 1:
            order = rng.permutation(num_experts)
            rank_perm = rng.permutation(ep_size).astype(np.int32)
        else:
            noise = rng.normal(0.0, 0.20 * std_rs, size=num_experts)
            order = np.argsort(-(row_score + noise), kind="mergesort")
            rank_perm = rng.permutation(ep_size).astype(np.int32)

        home, r_cost = _solve_trial(g, order, rank_perm, caps)
        obj = float(np.sum(r_cost[home, idx_all]))
        if obj < best_obj:
            best_obj = obj
            best_home = home

    # Linear placement groups by rank and preserves checkpoint order within it.
    return np.argsort(best_home, kind="stable")


def _load_gate_weights_from_safetensors(
    model_dir: str, spec: EpDispersionSpec
) -> dict[int, torch.Tensor]:
    from safetensors import safe_open

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
    else:
        filename = "model.safetensors"
        with safe_open(
            os.path.join(model_dir, filename), framework="pt", device="cpu"
        ) as sf:
            weight_map = dict.fromkeys(sf.keys(), filename)

    by_file: dict[str, list[tuple[int, str]]] = {}
    for lid in spec.layer_ids:
        for prefix in spec.raw_prefixes:
            key = prefix.format(lid) + ".gate.weight"
            if key in weight_map:
                by_file.setdefault(weight_map[key], []).append((lid, key))
                break
        else:
            raise ValueError(f"No router weight for layer {lid} in {model_dir}")

    def read_shard(fname: str) -> dict[int, torch.Tensor]:
        with safe_open(
            os.path.join(model_dir, fname), framework="pt", device="cpu"
        ) as sf:
            return {
                lid: sf.get_tensor(key)[: spec.num_routed_experts]
                for lid, key in by_file[fname]
            }

    out: dict[int, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for shard in pool.map(read_shard, by_file):
            out.update(shard)
    return out


def build_init_disperse_permutations(
    model_dir: str, spec: EpDispersionSpec
) -> EpWeightPlan:
    """Broadcast FP32 probe products, solve layers on their owners and gather."""
    t0 = time.perf_counter()
    ep_group = get_ep_group()
    rank = ep_group.rank_in_group
    ep_size = ep_group.world_size
    bcast_dev = ep_group.device
    sorted_lids = sorted(spec.layer_ids)
    n_layers = len(sorted_lids)
    num_routed_experts = spec.num_routed_experts
    if rank == 0:
        gates_map = _load_gate_weights_from_safetensors(model_dir, spec)
        grams_dev = _compute_probe_grams(
            [gates_map[lid] for lid in sorted_lids], bcast_dev
        )
        del gates_map
    else:
        grams_dev = torch.empty(
            (n_layers, num_routed_experts, num_routed_experts),
            dtype=torch.float32,
            device=bcast_dev,
        )

    # Broadcast the original FP32 products. Normalize in FP64 only on the owner.
    ep_group.broadcast(grams_dev, src=0)
    grams_cpu = grams_dev[rank::ep_size].cpu().numpy()
    del grams_dev

    rows_per_rank = math.ceil(n_layers / ep_size)
    local_table = torch.zeros((rows_per_rank, num_routed_experts), dtype=torch.int32)
    for k, row in enumerate(range(rank, n_layers, ep_size)):
        order = _solve_layer(grams_cpu[k], ep_size, sorted_lids[row])
        local_table[k].copy_(torch.from_numpy(order))

    gathered = ep_group.all_gather(local_table.to(device=bcast_dev), dim=0).cpu()
    # Undo the strided ownership of layers and remove padding on the last shard.
    table_cpu = (
        gathered.view(ep_size, rows_per_rank, num_routed_experts)
        .transpose(0, 1)
        .flatten(0, 1)[:n_layers]
    )
    new_to_old = dict(zip(sorted_lids, table_cpu.long()))
    old_to_new = {lid: order.argsort() for lid, order in new_to_old.items()}

    if rank == 0:
        digest = hashlib.sha256(table_cpu.numpy().tobytes()).hexdigest()[:12]
        logger.info(
            "EP covariance initial placement: layers=%d..%d "
            "(%d) E=%d R=%d sha=%s (%.2f s)",
            sorted_lids[0],
            sorted_lids[-1],
            n_layers,
            num_routed_experts,
            ep_size,
            digest,
            time.perf_counter() - t0,
        )
    return EpWeightPlan(spec.raw_prefixes, new_to_old, old_to_new)
