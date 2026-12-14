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
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.parallel import ExpertPlacementStrategy

logger = init_logger(__name__)

_DEFAULT_NUM_RESTARTS = 4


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
    out = np.empty((n_layers, num_experts, num_experts), dtype=np.float64)
    for li, u in enumerate(weights):
        if n_layers == 1:
            gram = u @ u.T
        else:
            # A single E x (L * E) workspace, never the full (L * E)^2.
            response = (u @ directions.T).relu_()
            response -= response.mean(dim=1, keepdim=True)
            gram = response @ response.T
            del response
        out[li] = _gram_to_correlation(gram.cpu().numpy().astype(np.float64))
    return out


def _rank_capacities(num_experts: int, ep_size: int) -> np.ndarray:
    base, rem = divmod(num_experts, ep_size)
    return np.array(
        [base + (1 if r < rem else 0) for r in range(ep_size)], dtype=np.int32
    )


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

        home = np.empty(num_experts, dtype=np.int32)
        r_cost = np.zeros((ep_size, num_experts), dtype=np.float64)
        rc = np.zeros(ep_size, dtype=np.int32)
        for e in order:
            avail = rank_perm[rc[rank_perm] < caps[rank_perm]]
            r = int(avail[int(np.argmin(r_cost[avail, e]))])
            home[e] = r
            r_cost[r] += g[e]
            rc[r] += 1

        for _ in range(max_iters):
            improved = 0
            for e1 in range(num_experts):
                r1 = int(home[e1])
                r2s = home
                cur_c = (r_cost[r1, e1] - diag[e1]) + (r_cost[r2s, idx_all] - diag)
                new_c = (r_cost[r2s, e1] - g[e1]) + (r_cost[r1] - g[e1])
                delta = new_c - cur_c
                delta[r2s == r1] = 0.0
                e2 = int(np.argmin(delta))
                if delta[e2] < -1e-10:
                    r2 = int(home[e2])
                    home[e1], home[e2] = r2, r1
                    diff = g[e2] - g[e1]
                    r_cost[r1] += diff
                    r_cost[r2] -= diff
                    improved += 1
            if improved == 0:
                break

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

    out: dict[int, np.ndarray] = {}
    for fname, items in by_file.items():
        with safe_open(
            os.path.join(model_dir, fname), framework="pt", device="cpu"
        ) as sf:
            for lid, key in items:
                out[lid] = sf.get_tensor(key)[:num_routed_experts].float().numpy()
    return out


_PERM_CACHE: dict[
    tuple[str, str, tuple[int, ...], int, int, str],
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

    grams_dev = torch.empty(
        (n_layers, num_routed_experts, num_routed_experts),
        dtype=torch.float64,
        device=bcast_dev,
    )
    if rank == 0:
        gates_map = _load_gate_weights_from_safetensors(
            model_dir, gate_key_template, sorted_lids, num_routed_experts
        )
        grams_np = compute_dispersion_grams(
            [gates_map[lid] for lid in sorted_lids], compute_device=bcast_dev
        )
        grams_dev.copy_(torch.from_numpy(grams_np))

    ep_group.broadcast(grams_dev, src=0)
    grams_cpu = grams_dev.cpu().numpy()
    del grams_dev

    rows_per_rank = math.ceil(n_layers / ep_size)
    local_table = torch.zeros((rows_per_rank, num_routed_experts), dtype=torch.int32)
    for k, row in enumerate(range(rank, n_layers, ep_size)):
        lid = sorted_lids[row]
        home = disperse_from_gram(
            grams_cpu[row], ep_size=ep_size, layer_seed=lid, n_restarts=n_restarts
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
