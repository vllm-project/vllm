# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time zero-data EP expert dispersion via CKA^2 cross-layer routing subspaces.

Under default sequential expert-to-rank placement (``linear``), semantically
co-activated hot experts frequently co-locate on the same EP rank during a
prefill chunk or batch, causing severe max-rank Grouped-GEMM straggler latency
even when per-expert average load is balanced.

Configured via ``eplb_config.pclb.predict_load=True`` (strictly ``kK=0``: zero
redundant expert slots, zero extra HBM, zero runtime overhead, and
bit-equivalent MoE outputs), this module computes a per-layer bijection
``new_to_old[e_new] = e_old`` once at model load time using only the
checkpoint's ``gate.weight`` matrices:

1. Center each layer's router weights across experts (removing the shared
   common-mode direction) and normalize per-dimension RMS to 1, yielding
   ``U_l``.
2. Build a parameter-free layer-adaptive cross-layer routing Gram where each
   peer layer ``k != l`` is weighted by its exact squared linear CKA subspace
   alignment ``CKA(U_l, U_k)^2``:
   ``G_l = sum_{k != l} CKA(U_l, U_k)^2 * (U_l U_k^T)(U_k U_l^T)``.
   This filters out non-routing residual-stream noise dimensions while
   naturally capturing depth-dependent routing subspace locality with zero
   window or decay hyperparameters.
3. Map the filtered correlation matrix ``rho`` through the exact
   Plackett-Mehler bivariate normal tail covariance kernel
   ``K(rho; t) = (Phi_2(t, t; rho) - Phi_bar(t)^2) / (Phi_bar(t)(1 - Phi_bar(t)))``,
   preserving negative-cosine attraction so anti-correlated experts co-locate
   to cancel bursts while repelling positively correlated experts across ranks.
4. Solve balanced anti-clustering via multi-start hub-ordered greedy + exact
   2-opt sharded in parallel across EP ranks, then synchronously permute
   ``gate.weight``/``bias`` and expert FFN weights during checkpoint loading.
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

# 16-point Gauss-Legendre quadrature nodes and weights on [0, 1] for the exact
# Plackett integral of Phi_2(t, t; rho) - Phi_bar(t)^2.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_T = 0.5 * (_GL_X + 1.0)
_GL_WT = 0.5 * _GL_W

# Analytical bivariate-normal tail threshold for chunk-level co-activation.
_DEFAULT_MEHLER_T = 1.5
_DEFAULT_NUM_RESTARTS = 8


def mehler_bvn_kernel(rho: np.ndarray, t: float = _DEFAULT_MEHLER_T) -> np.ndarray:
    """Exact normalized Gaussian-copula top-k indicator covariance kernel.

    Uses Plackett's identity with substitution ``r = sin(theta)``:
        Phi_2(t, t; rho) - Phi_bar(t)^2
            = (1 / 2pi) * integral_0^{arcsin(rho)} exp(-t^2 / (1 + sin(theta))) dtheta

    Returns a symmetric, positive semi-definite matrix with unit diagonal:
    positive off-diagonals repel co-activated experts onto distinct EP ranks,
    while negative off-diagonals attract anti-correlated experts onto the same
    rank to cancel burst load.
    """
    r = np.clip(np.asarray(rho, dtype=np.float64), -0.999, 0.999)
    a = np.arcsin(r)
    t2 = float(t) * float(t)
    acc = np.zeros_like(a)
    for xk, wk in zip(_GL_T, _GL_WT):
        acc += wk * np.exp(-t2 / (1.0 + np.sin(a * xk)))
    kernel = (a * acc) / (2.0 * math.pi)
    p = 0.5 * math.erfc(float(t) / math.sqrt(2.0))
    diag_var = p * (1.0 - p)
    np.fill_diagonal(kernel, diag_var)
    if diag_var > 1e-12:
        kernel /= diag_var
    return kernel


def _gram_to_correlation(gram: np.ndarray) -> np.ndarray:
    g = 0.5 * (gram + gram.T)
    diag = np.maximum(np.sqrt(np.maximum(np.diag(g), 1e-12)), 1e-9)
    corr = g / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return corr


def compute_dispersion_grams(
    gates: list[np.ndarray],
    *,
    mehler_t: float = _DEFAULT_MEHLER_T,
    compute_device: torch.device | str | None = None,
) -> np.ndarray:
    """Build per-layer ``[L, E, E]`` float64 Plackett-Mehler dispersion Grams.

    Uses parameter-free CKA^2 self-weighted cross-layer routing subspaces
    (falling back to the centered self-Gram when ``len(gates) == 1``).

    Args:
        gates: List of ``L`` routed gate weight matrices, each ``[E, H]``.
        mehler_t: Threshold parameter for the Plackett-Mehler kernel.
        compute_device: Optional torch device (CUDA accelerates large GEMMs;
            falls back to CPU when ``None``).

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

    # Center each layer across experts and normalize per-dimension RMS to 1.
    sqrt_h = math.sqrt(float(hidden_size))
    u_layers: list[torch.Tensor] = []
    for w in gates:
        if w.shape != (num_experts, hidden_size):
            raise ValueError(
                f"Inconsistent gate shape {w.shape}; "
                f"expected {(num_experts, hidden_size)}."
            )
        wt = torch.as_tensor(w, dtype=torch.float32, device=dev)
        wmc = wt - wt.mean(dim=0, keepdim=True)
        fn = float(torch.linalg.norm(wmc).item())
        u_layers.append(wmc * (sqrt_h / max(fn, 1e-9)))

    raw_grams: list[np.ndarray]
    if n_layers == 1:
        u0 = u_layers[0]
        raw_grams = [(u0 @ u0.T).cpu().numpy().astype(np.float64)]
    else:
        # Parameter-free CKA^2 self-weighted cross-layer routing covariance:
        #   G_l = sum_{k != l} CKA(U_l, U_k)^2 * (U_l U_k^T)(U_k U_l^T)
        # Exploit symmetry P_{kl} = P_{lk}^T to halve cross-layer matmuls.
        frob_self = [
            max(float(torch.linalg.norm(u @ u.T).item()), 1e-12) for u in u_layers
        ]
        accum = [
            torch.zeros((num_experts, num_experts), dtype=torch.float32, device=dev)
            for _ in range(n_layers)
        ]
        for li in range(n_layers):
            ul = u_layers[li]
            fl = frob_self[li]
            for ki in range(li + 1, n_layers):
                uk = u_layers[ki]
                p = ul @ uk.T  # [E, E]
                cka = float(torch.sum(p * p).item()) / (fl * frob_self[ki])
                weight = cka * cka
                if weight > 0.0:
                    accum[li].addmm_(p, p.T, beta=1.0, alpha=weight)
                    accum[ki].addmm_(p.T, p, beta=1.0, alpha=weight)
        raw_grams = [g.cpu().numpy().astype(np.float64) for g in accum]

    out = np.empty((n_layers, num_experts, num_experts), dtype=np.float64)
    for li, g_raw in enumerate(raw_grams):
        corr = _gram_to_correlation(g_raw)
        out[li] = mehler_bvn_kernel(corr, t=mehler_t)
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
    """Multi-start hub-ordered greedy + exact 2-opt balanced anti-clustering.

    Minimizes total intra-rank Gram ``sum_r sum_{i, j in r} G[i, j]`` subject
    to exact EP rank capacities matching ``determine_expert_map``. Works for
    arbitrary symmetric (including signed / PSD) matrices and arbitrary
    ``(num_experts, ep_size)``.
    """
    num_experts = int(gram.shape[0])
    if ep_size <= 1 or num_experts <= 1:
        return np.zeros(num_experts, dtype=np.int32)

    caps = _rank_capacities(num_experts, ep_size)
    g = np.asarray(gram, dtype=np.float64)
    g = 0.5 * (g + g.T)
    diag = np.diag(g).copy()

    # Hub energy score: place strongly clustered experts first so they spread
    # across distinct ranks before filling remaining slots.
    g_off = g.copy()
    np.fill_diagonal(g_off, 0.0)
    row_score = np.sqrt(np.sum(np.maximum(g_off, 0.0) ** 2, axis=1)) + 0.25 * diag
    std_rs = max(float(row_score.std()), 1e-9)

    rng = np.random.default_rng(10007 + int(layer_seed) * 97)
    idx_all = np.arange(num_experts)
    best_home: np.ndarray | None = None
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
                # Exact 2-opt delta for swapping e1 (in r1) <-> e2 (in r2):
                #   delta = 2 * ((r_cost[r1, e2] + r_cost[r2, e1] - 2*g[e1, e2])
                #                - (r_cost[r1, e1] + r_cost[r2, e2] - d1 - d2))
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

    assert best_home is not None
    return best_home


def home_rank_to_bijection(
    home_rank: np.ndarray,
    ep_size: int,
    placement: ExpertPlacementStrategy = "linear",
) -> np.ndarray:
    """Convert balanced rank assignment ``home_rank[e_old]`` to ``new_to_old[e_new]``.

    The resulting global expert indices ``e_new`` align with vLLM's
    ``determine_expert_map(..., expert_placement_strategy=placement)`` so that
    each checkpoint expert ``e_old`` lands on its target rank ``home_rank[e_old]``.
    """
    num_experts = int(home_rank.shape[0])
    caps = _rank_capacities(num_experts, ep_size)
    new_to_old = np.empty(num_experts, dtype=np.int32)
    if placement == "linear":
        offset = 0
        for r in range(ep_size):
            members = np.where(home_rank == r)[0].astype(np.int32)
            if members.shape[0] != int(caps[r]):
                raise RuntimeError(
                    f"Rank {r} got {members.shape[0]} experts, expected {int(caps[r])}."
                )
            new_to_old[offset : offset + int(caps[r])] = members
            offset += int(caps[r])
    elif placement == "round_robin":
        for r in range(ep_size):
            members = np.where(home_rank == r)[0].astype(np.int32)
            if members.shape[0] != int(caps[r]):
                raise RuntimeError(
                    f"Rank {r} got {members.shape[0]} experts, expected {int(caps[r])}."
                )
            new_to_old[r::ep_size] = members
    else:
        raise ValueError(f"Unknown expert_placement_strategy: {placement!r}")
    return new_to_old


def _resolve_local_checkpoint_dir(model_dir: str) -> str | None:
    """Return local directory holding safetensors checkpoint files, if available."""
    if os.path.isdir(model_dir) and (
        os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json"))
        or os.path.isfile(os.path.join(model_dir, "model.safetensors"))
    ):
        return model_dir
    return None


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
            if key not in weight_map:
                raise KeyError(f"Gate key {key!r} not found in {index_path}")
            by_file.setdefault(weight_map[key], []).append((lid, key))
    else:
        single_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.isfile(single_path):
            raise FileNotFoundError(
                f"Neither {index_path} nor {single_path} exists for init_disperse."
            )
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
    """Compute and broadcast per-layer ``(new_to_old, old_to_new)`` bijections.

    When ``enabled`` is ``None``, reads ``eplb_config.pclb.predict_load`` from
    the active ``VllmConfig.parallel_config``. Returns ``None`` when disabled,
    ``ep_size <= 1``, or ``layer_ids`` is empty.

    Computation is parallelized across EP ranks: rank 0 builds the compact
    ``[L, E, E]`` float64 Grams and broadcasts them, each rank solves its
    ``row % ep_size == rank`` subset of layers via deterministic layer-seeded
    multi-start 2-opt, and ``all_gather`` collects the shared ``[L, E]`` table.
    """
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

    ckpt_dir = _resolve_local_checkpoint_dir(model_dir)
    if ckpt_dir is None:
        logger.warning_once(
            "Skipping EP predict_load: local safetensors checkpoint not found at %r.",
            model_dir,
        )
        return None

    t0 = time.perf_counter()
    ep_group = get_ep_group()
    if ep_group.world_size != ep_size:
        raise RuntimeError(
            f"EP world_size mismatch: {ep_group.world_size} vs {ep_size}"
        )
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
            ckpt_dir, gate_key_template, sorted_lids, num_routed_experts
        )
        gates_list = [gates_map[lid] for lid in sorted_lids]
        grams_np = compute_dispersion_grams(gates_list, compute_device=bcast_dev)
        grams_dev.copy_(torch.from_numpy(grams_np))

    ep_group.broadcast(grams_dev, src=0)
    grams_cpu = grams_dev.cpu().numpy()
    del grams_dev

    # Shard layer solves across EP ranks so multi-start 2-opt runs in parallel,
    # then all_gather the compact int32 table (byte-safe across all backends).
    rows_per_rank = math.ceil(n_layers / ep_size)
    local_table = torch.zeros((rows_per_rank, num_routed_experts), dtype=torch.int32)
    for k, row in enumerate(range(rank, n_layers, ep_size)):
        lid = sorted_lids[row]
        home = disperse_from_gram(
            grams_cpu[row],
            ep_size=ep_size,
            layer_seed=lid,
            n_restarts=n_restarts,
        )
        n2o = home_rank_to_bijection(home, ep_size, placement=placement)
        local_table[k].copy_(torch.from_numpy(n2o))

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
        if not torch.equal(torch.sort(n2o).values, arange_e):
            raise RuntimeError(
                f"init_disperse non-bijection on layer {lid} rank {rank}"
            )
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
