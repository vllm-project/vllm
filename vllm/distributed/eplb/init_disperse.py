# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time zero-data EP expert dispersion (``eplb_config.pclb.predict_load``).

Correlates experts by their positive responses to all centered router rows,
then minimizes intra-rank variance ``sum_r ||sum_{i in r} z_i||^2`` (``kK=0``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import torch
from numba import njit

from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.parallel import ExpertPlacementStrategy

logger = init_logger(__name__)

_DEFAULT_NUM_RESTARTS = 4


def permute_moe_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    permutations: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Keep gate rows, correction biases, expert weights and scales aligned."""
    for name, weight in weights:
        prefix, sep, tail = name.partition(".experts.")
        if sep and prefix in permutations:
            expert, _, suffix = tail.partition(".")
            if not expert.isdecimal() or not suffix:
                raise ValueError(f"Expected an individual expert tensor, got {name}")
            new_id = int(permutations[prefix][1][int(expert)])
            name = f"{prefix}.experts.{new_id}.{suffix}"
        elif name.endswith((".gate.weight", ".gate.e_score_correction_bias")):
            prefix = name.rsplit(".gate.", 1)[0]
            if prefix in permutations:
                indices = permutations[prefix][0].to(weight.device)
                weight = weight.index_select(0, indices)
        yield name, weight


def _gram_to_correlation(gram: np.ndarray) -> np.ndarray:
    g = 0.5 * (gram + gram.T)
    diag = np.maximum(np.sqrt(np.maximum(np.diag(g), 1e-12)), 1e-9)
    corr = g / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return corr


def compute_dispersion_grams(
    gates: list[np.ndarray],
    *,
    compute_device: torch.device | str | None = None,
) -> np.ndarray:
    """Compare rectified responses to router directions across all layers.

    Only positive alignment contributes to a response. Centering the responses
    still permits negative correlations between mutually exclusive experts.
    The single-layer case keeps the original centered cosine fallback.
    """
    grams = _compute_probe_grams(gates, compute_device).cpu().numpy()
    return np.stack([_gram_to_correlation(g.astype(np.float64)) for g in grams])


def _compute_probe_grams(
    gates: list[np.ndarray], compute_device: torch.device | str | None
) -> torch.Tensor:
    if not gates:
        raise ValueError("gates must be non-empty.")

    n_layers = len(gates)
    num_experts, hidden_size = gates[0].shape
    dev = (
        torch.device(compute_device)
        if compute_device is not None
        else torch.device("cpu")
    )

    weights = torch.empty(
        (n_layers, num_experts, hidden_size), device=dev, dtype=torch.float32
    )
    for target, gate in zip(weights, gates):
        target.copy_(torch.as_tensor(gate))
    weights -= weights.mean(dim=1, keepdim=True)
    if n_layers == 1:
        weights *= math.sqrt(hidden_size) / weights.norm().clamp_min(1e-9)
    else:
        weights /= weights.norm(dim=2, keepdim=True).clamp_min(1e-9)
    directions = weights.flatten(0, 1)
    out = weights.new_empty((n_layers, num_experts, num_experts))
    for li, u in enumerate(weights):
        if n_layers == 1:
            torch.mm(u, u.T, out=out[li])
        else:
            # A single E x (L * E) workspace, never the full (L * E)^2.
            response = (u @ directions.T).relu_()
            response -= response.mean(dim=1, keepdim=True)
            torch.mm(response, response.T, out=out[li])
            del response
    return out


def _rank_capacities(num_experts: int, ep_size: int) -> np.ndarray:
    base, rem = divmod(num_experts, ep_size)
    return np.array(
        [base + (1 if r < rem else 0) for r in range(ep_size)], dtype=np.int32
    )


@njit(cache=True, nogil=True)
def _solve_trial(
    g: np.ndarray,
    order: np.ndarray,
    rank_perm: np.ndarray,
    caps: np.ndarray,
    max_iters: int,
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

    for _ in range(max_iters):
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


def disperse_from_gram(
    gram: np.ndarray,
    ep_size: int = 8,
    layer_seed: int = 0,
    n_restarts: int = _DEFAULT_NUM_RESTARTS,
) -> np.ndarray:
    """Multi-start hub-ordered greedy + exact 2-opt balanced anti-clustering."""
    num_experts = int(gram.shape[0])
    if ep_size <= 1 or num_experts <= 1:
        return np.zeros(num_experts, dtype=np.int32)

    caps = _rank_capacities(num_experts, ep_size)
    g = np.asarray(gram, dtype=np.float64)
    g = 0.5 * (g + g.T)
    diag = np.diag(g).copy()

    g_off = g.copy()
    np.fill_diagonal(g_off, 0.0)
    row_score = np.sqrt(np.sum(np.maximum(g_off, 0.0) ** 2, axis=1)) + 0.25 * diag
    std_rs = max(float(row_score.std()), 1e-9)

    rng = np.random.default_rng(10007 + int(layer_seed) * 97)
    idx_all = np.arange(num_experts)
    best_home = np.zeros(num_experts, dtype=np.int32)
    best_obj = float("inf")
    restarts = max(int(n_restarts), 1)
    max_iters = 20 if restarts > 1 else 12

    for trial in range(restarts):
        if trial == 0:
            order = np.argsort(-row_score, kind="mergesort")
            rank_perm = np.array(
                [(int(layer_seed) + r) % ep_size for r in range(ep_size)],
                dtype=np.int32,
            )
        elif trial == restarts - 1 and restarts >= 4:
            order = rng.permutation(num_experts)
            rank_perm = rng.permutation(ep_size).astype(np.int32)
        else:
            noise = rng.normal(0.0, 0.20 * std_rs, size=num_experts)
            order = np.argsort(-(row_score + noise), kind="mergesort")
            rank_perm = rng.permutation(ep_size).astype(np.int32)

        home, r_cost = _solve_trial(g, order, rank_perm, caps, max_iters)
        obj = float(np.sum(r_cost[home, idx_all]))
        if obj < best_obj:
            best_obj = obj
            best_home = home.copy()

    return best_home


def home_rank_to_bijection(
    home_rank: np.ndarray,
    ep_size: int,
    placement: ExpertPlacementStrategy = "linear",
) -> np.ndarray:
    """Convert balanced ``home_rank[e_old]`` into ``new_to_old[e_new]`` matching
    ``determine_expert_map(..., expert_placement_strategy=placement)``."""
    if placement not in ("linear", "round_robin"):
        raise ValueError(f"Unknown expert_placement_strategy: {placement!r}")
    num_experts = int(home_rank.shape[0])
    caps = _rank_capacities(num_experts, ep_size)
    new_to_old = np.empty(num_experts, dtype=np.int32)
    offset = 0
    for r in range(ep_size):
        members = np.where(home_rank == r)[0].astype(np.int32)
        cap = int(caps[r])
        if members.shape[0] != cap:
            raise RuntimeError(
                f"Rank {r} got {members.shape[0]} experts, expected {cap}."
            )
        if placement == "linear":
            new_to_old[offset : offset + cap] = members
            offset += cap
        else:
            new_to_old[r::ep_size] = members
    return new_to_old


def _load_gate_weights_from_safetensors(
    model_dir: str,
    gate_key_template: str,
    layer_ids: list[int],
    num_routed_experts: int,
) -> dict[int, np.ndarray]:
    from safetensors import safe_open

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        by_file: dict[str, list[tuple[int, str]]] = {}
        for lid in layer_ids:
            key = gate_key_template.format(lid)
            by_file.setdefault(weight_map[key], []).append((lid, key))
    else:
        by_file = {
            "model.safetensors": [
                (lid, gate_key_template.format(lid)) for lid in layer_ids
            ]
        }

    def read_shard(fname: str) -> dict[int, np.ndarray]:
        with safe_open(
            os.path.join(model_dir, fname), framework="pt", device="cpu"
        ) as sf:
            return {
                lid: sf.get_tensor(key)[:num_routed_experts].float().numpy()
                for lid, key in by_file[fname]
            }

    out: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for shard in pool.map(read_shard, by_file):
            out.update(shard)
    return out


_PERM_CACHE: dict[
    tuple[str, str, tuple[int, ...], int, int, str, int],
    tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]],
] = {}


def build_init_disperse_permutations(
    *,
    model_dir: str,
    gate_key_template: str,
    layer_ids: list[int],
    num_routed_experts: int,
    ep_size: int,
    enabled: bool | None = None,
    placement: ExpertPlacementStrategy = "linear",
    n_restarts: int = _DEFAULT_NUM_RESTARTS,
    device: torch.device | str | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]] | None:
    """Compute and broadcast per-layer ``(new_to_old, old_to_new)`` bijections
    across EP ranks (sharded layer solves + ``all_gather``)."""
    if enabled is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_cfg = get_current_vllm_config_or_none()
        if vllm_cfg is None:
            return None
        enabled = vllm_cfg.parallel_config.eplb_config.pclb.predict_load
        placement = vllm_cfg.parallel_config.expert_placement_strategy

    if not enabled or ep_size <= 1 or not layer_ids:
        return None

    sorted_lids = sorted(set(layer_ids))
    cache_key = (
        model_dir,
        gate_key_template,
        tuple(sorted_lids),
        num_routed_experts,
        ep_size,
        placement,
        n_restarts,
    )
    if cache_key in _PERM_CACHE:
        return _PERM_CACHE[cache_key]

    has_safetensors = os.path.isdir(model_dir) and (
        os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json"))
        or os.path.isfile(os.path.join(model_dir, "model.safetensors"))
    )
    if not has_safetensors:
        logger.warning_once(
            "Skipping EP predict_load: local safetensors checkpoint not found at %r.",
            model_dir,
        )
        return None

    t0 = time.perf_counter()
    ep_group = get_ep_group()
    rank = ep_group.rank_in_group
    n_layers = len(sorted_lids)

    if device is not None:
        bcast_dev = torch.device(device)
    elif torch.accelerator.is_available():
        accel = torch.accelerator.current_accelerator()
        bcast_dev = torch.device(
            accel.type if accel is not None else "cuda",
            torch.accelerator.current_device_index(),
        )
    else:
        bcast_dev = torch.device("cpu")

    if rank == 0:
        gates_map = _load_gate_weights_from_safetensors(
            model_dir, gate_key_template, sorted_lids, num_routed_experts
        )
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
        lid = sorted_lids[row]
        corr = _gram_to_correlation(grams_cpu[k].astype(np.float64))
        home = disperse_from_gram(
            corr, ep_size=ep_size, layer_seed=lid, n_restarts=n_restarts
        )
        local_table[k].copy_(
            torch.from_numpy(home_rank_to_bijection(home, ep_size, placement=placement))
        )

    gathered = ep_group.all_gather(local_table.to(device=bcast_dev), dim=0).cpu()
    table_cpu = torch.empty((n_layers, num_routed_experts), dtype=torch.int32)
    for r in range(ep_size):
        for k, row in enumerate(range(r, n_layers, ep_size)):
            table_cpu[row].copy_(gathered[r * rows_per_rank + k])

    new_to_old: dict[int, torch.Tensor] = {}
    old_to_new: dict[int, torch.Tensor] = {}
    arange_e = torch.arange(num_routed_experts, dtype=torch.int64)
    for row, lid in enumerate(sorted_lids):
        n2o = table_cpu[row].to(torch.int64)
        o2n = torch.empty_like(n2o)
        o2n[n2o] = arange_e
        new_to_old[lid] = n2o
        old_to_new[lid] = o2n

    if rank == 0:
        digest = hashlib.sha256(table_cpu.numpy().tobytes()).hexdigest()[:12]
        logger.info(
            "EP predict_load enabled: placement=%s layers=%d..%d "
            "(%d) E=%d R=%d sha=%s (%.2f s)",
            placement,
            sorted_lids[0],
            sorted_lids[-1],
            n_layers,
            num_routed_experts,
            ep_size,
            digest,
            time.perf_counter() - t0,
        )
    _PERM_CACHE[cache_key] = (new_to_old, old_to_new)
    return new_to_old, old_to_new
