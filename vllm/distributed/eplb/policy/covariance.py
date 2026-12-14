# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, CovarianceEplbStats, EplbStats
from .default import DefaultEplbPolicy

_DEFAULT_TILE_M = 32
_PAYBACK_TOKENS_PER_EXPERT = 1500.0


def infer_moe_tile_m(model: object) -> int:
    moe_layers = getattr(model, "moe_layers", None)
    if not moe_layers:
        return _DEFAULT_TILE_M
    layer = moe_layers[0]
    routed = getattr(layer, "routed_experts", None)

    for obj in (layer, routed):
        get_block_m = getattr(obj, "get_block_m", None)
        if callable(get_block_m):
            try:
                bm = int(get_block_m(1))
                if bm > 0:
                    return bm
            except Exception:
                pass

    for obj in (
        layer,
        getattr(layer, "quant_method", None),
        routed,
        getattr(routed, "quant_method", None),
    ):
        blk = getattr(obj, "weight_block_size", None)
        if isinstance(blk, (list, tuple)) and blk:
            try:
                bm = int(blk[0])
                if bm > 1:
                    return bm
            except (TypeError, ValueError):
                pass

    return _DEFAULT_TILE_M


def compute_load_gram_from_window(
    expert_load_window_cpu: torch.Tensor,
    physical_to_logical_cpu: torch.Tensor,
    num_logical_experts: int,
    num_gpus: int,
    cpu_group: object,
    tile_m: int = _DEFAULT_TILE_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window_size, num_layers, _ = expert_load_window_cpu.shape
    tile_m_int = max(int(tile_m), 1)
    p2l = physical_to_logical_cpu.to(dtype=torch.long)

    buf = torch.zeros(
        (window_size, num_layers, num_logical_experts + 1),
        dtype=expert_load_window_cpu.dtype,
    )
    idx = (
        p2l.masked_fill(p2l < 0, num_logical_experts)
        .unsqueeze(0)
        .expand_as(expert_load_window_cpu)
    )
    buf.scatter_add_(dim=-1, index=idx, src=expert_load_window_cpu)
    win_log = buf[..., :-1].contiguous()
    if cpu_group is not None:
        torch.distributed.all_reduce(win_log, group=cpu_group)

    global_sum = win_log.sum(dim=0, dtype=torch.int64)
    if tile_m_int > 1:
        cost = torch.where(
            win_log > 0,
            1 + (win_log + (tile_m_int - 1)) // tile_m_int,
            torch.zeros_like(win_log),
        ).float()
    else:
        cost = win_log.float()

    step_tot = cost.sum(dim=-1)
    layer_cost_tot = step_tot.sum(dim=0)
    active_steps = (step_tot > 0).sum(dim=0, dtype=torch.float32).clamp_min(1.0)
    u_lwe = (
        (cost * torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
        .transpose(0, 1)
        .contiguous()
    )
    gram_acc = torch.bmm(u_lwe.transpose(1, 2), u_lwe)
    scale = torch.where(
        layer_cost_tot > 0,
        (float(num_gpus) ** 2) / layer_cost_tot.clamp_min(1.0),
        torch.zeros_like(layer_cost_tot),
    )
    load_gram = gram_acc * scale.view(num_layers, 1, 1)
    load_gram = 0.5 * (load_gram + load_gram.transpose(1, 2))
    return global_sum, load_gram, active_steps


def _init_ranks(
    G_log: np.ndarray,
    G0: np.ndarray,
    old_phy2log: np.ndarray | None,
    num_ranks: int,
) -> tuple[np.ndarray, bool]:
    num_items = G_log.shape[0]
    cap = num_items // num_ranks
    is_bijection = (
        old_phy2log is not None
        and old_phy2log.shape[0] == num_items
        and np.array_equal(np.sort(old_phy2log), np.arange(num_items, dtype=np.int64))
    )
    if is_bijection:
        assert old_phy2log is not None
        rank_of = np.empty(num_items, dtype=np.int64)
        rank_of[old_phy2log] = np.repeat(np.arange(num_ranks, dtype=np.int64), cap)
        return rank_of, True

    rank_of = np.empty(num_items, dtype=np.int64)
    counts = np.zeros(num_ranks, dtype=np.int64)
    S = np.zeros((num_items, num_ranks), dtype=np.float64)
    for p_idx in np.argsort(-np.diag(G_log), kind="mergesort"):
        r = int(np.argmin(np.where(counts < cap, S[p_idx], np.inf)))
        rank_of[p_idx] = r
        counts[r] += 1
        S[:, r] += G0[:, p_idx]
    return rank_of, False


def _steepest_two_opt(
    G0_f: np.ndarray,
    rank_of_init: np.ndarray,
    num_ranks: int,
    max_swaps: int,
    min_delta_var: float,
) -> np.ndarray:
    num_items = G0_f.shape[0]
    if num_ranks <= 1 or num_items <= num_ranks or max_swaps <= 0:
        return rank_of_init.copy()

    rank_of = rank_of_init.copy()
    idx = np.arange(num_items)
    S = np.zeros((num_items, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        S[:, r] = G0_f[:, rank_of == r].sum(axis=1)

    half_thresh = min(-0.5 * num_ranks * min_delta_var, -1e-7)
    two_g0 = np.float32(2.0) * G0_f

    for _ in range(max_swaps):
        move_gain = S[:, rank_of] - S[idx, rank_of][:, None]
        delta = move_gain + move_gain.T - two_g0
        delta[rank_of[:, None] == rank_of[None, :]] = np.inf
        flat = int(np.argmin(delta))
        if float(delta.flat[flat]) >= half_thresh:
            break
        i, j = divmod(flat, num_items)
        a, b = int(rank_of[i]), int(rank_of[j])
        rank_of[i], rank_of[j] = b, a
        diff = G0_f[:, j] - G0_f[:, i]
        S[:, a] += diff
        S[:, b] -= diff

    return rank_of


def _placement_variance(
    G_log: np.ndarray, rank_of: np.ndarray, num_ranks: int
) -> float:
    if num_ranks <= 1:
        return 0.0
    same_rank = rank_of[:, None] == rank_of[None, :]
    total_sq = float(G_log[same_rank].sum())
    mean_sq = float(G_log.sum()) / float(num_ranks * num_ranks)
    return max(total_sq / float(num_ranks) - mean_sq, 0.0)


def _solve_layer(
    G_log: np.ndarray,
    old_phy2log: np.ndarray | None,
    num_ranks: int,
    active_steps: float | None,
    expected_rank_tokens: float | None = None,
) -> np.ndarray:
    num_log = G_log.shape[0]
    cap = num_log // num_ranks
    if float(np.abs(G_log).sum()) <= 1e-12:
        if (
            old_phy2log is not None
            and old_phy2log.shape[0] == num_log
            and not np.any(old_phy2log < 0)
        ):
            return old_phy2log.copy()
        return np.arange(num_log, dtype=np.int64)

    G0 = G_log.copy()
    np.fill_diagonal(G0, 0.0)
    G0_f = np.ascontiguousarray(G0, dtype=np.float32)

    rank_init, has_old_bijection = _init_ranks(G_log, G0, old_phy2log, num_ranks)
    n_steps = max(float(active_steps) if active_steps is not None else 64.0, 1.0)
    swap_thresh = 2.0 / (float(num_log) * math.sqrt(n_steps))
    best_rank = _steepest_two_opt(
        G0_f,
        rank_init,
        num_ranks=num_ranks,
        max_swaps=max(1, num_log // 2),
        min_delta_var=swap_thresh,
    )

    if has_old_bijection:
        assert old_phy2log is not None
        if np.array_equal(best_rank, rank_init):
            return old_phy2log.copy()
        if active_steps is not None:
            v_old = _placement_variance(G_log, rank_init, num_ranks)
            v_new = _placement_variance(G_log, best_rank, num_ranks)
            if v_old - v_new < 0.5 * v_old / math.sqrt(n_steps):
                return old_phy2log.copy()
            if expected_rank_tokens is not None:
                moved_experts = int(np.count_nonzero(best_rank != rank_init))
                if (
                    expected_rank_tokens * (math.sqrt(v_old) - math.sqrt(v_new))
                    <= _PAYBACK_TOKENS_PER_EXPERT * moved_experts
                ):
                    return old_phy2log.copy()

    out = np.empty(num_log, dtype=np.int64)
    for r in range(num_ranks):
        out[r * cap : (r + 1) * cap] = np.flatnonzero(best_rank == r)
    return out


class CovarianceEplbPolicy(AbstractEplbPolicy):
    requires_covariance_stats: ClassVar[bool] = True

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_layers, num_logical = stats.global_expert_load_window.shape
        if (
            not isinstance(stats, CovarianceEplbStats)
            or stats.num_replicas != num_logical
            or stats.num_nodes > 1
            or stats.num_replicas % stats.num_gpus != 0
        ):
            return DefaultEplbPolicy().rebalance_experts(
                stats, old_global_expert_indices
            )

        gram_np = (
            stats.expert_load_gram.float().cpu().numpy().astype(np.float64, copy=False)
        )
        steps_np = (
            stats.active_steps.float().cpu().numpy()
            if stats.active_steps is not None
            else None
        )
        old_np = (
            old_global_expert_indices.cpu().numpy()
            if old_global_expert_indices is not None
            else None
        )

        expected_rank_tokens: float | None = None
        if stats.step_interval is not None and steps_np is not None:
            total_hits = float(stats.global_expert_load_window.sum().item())
            denom = float(max(stats.load_duplication, 1) * stats.num_gpus)
            expected_rank_tokens = (total_hits / denom) * (
                float(stats.step_interval) / max(float(steps_np.sum()), 1.0)
            )

        phy2log_np = np.empty((num_layers, num_logical), dtype=np.int64)
        for layer_idx in range(num_layers):
            phy2log_np[layer_idx] = _solve_layer(
                gram_np[layer_idx],
                old_np[layer_idx] if old_np is not None else None,
                stats.num_gpus,
                float(steps_np[layer_idx]) if steps_np is not None else None,
                expected_rank_tokens,
            )

        if (
            old_np is not None
            and old_np.shape == phy2log_np.shape
            and not np.any(old_np < 0)
        ):
            phy2log_np = DefaultEplbPolicy.preserve_intragpu_slots(
                phy2log_np, stats.num_gpus, old_np
            )
        return torch.from_numpy(phy2log_np)
