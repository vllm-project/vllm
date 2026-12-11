# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Covariance-aware (2nd-order) EPLB policy."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, CovarianceEplbStats, EplbStats
from .default import DefaultEplbPolicy

_DEFAULT_TILE_M = 32
_DEFAULT_MAX_SWAP_DIVISOR = 2


def infer_moe_tile_m(model: object) -> int:
    """Infer MoE Grouped-GEMM M-tile size ``B_M`` from ``model.moe_layers``."""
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
        if isinstance(blk, (list, tuple)) and len(blk) >= 1:
            try:
                bm = int(blk[0])
                if bm > 1:
                    return bm
            except (TypeError, ValueError):
                pass

    return _DEFAULT_TILE_M


def _roofline_cost(counts: torch.Tensor, tile_m: int) -> torch.Tensor:
    """Roofline per-expert work: 1 cold weight read + ceil(c / B_M) M-tiles."""
    if tile_m > 1:
        return torch.where(
            counts > 0,
            1 + (counts + (tile_m - 1)) // tile_m,
            torch.zeros_like(counts),
        ).float()
    return counts.float()


def compute_load_gram_from_window(
    expert_load_window: torch.Tensor,
    physical_to_logical: torch.Tensor,
    num_logical_experts: int,
    num_gpus: int,
    allreduce_fn: Callable[[list[torch.Tensor]], list[torch.Tensor]],
    chunk_size: int = 128,
    tile_m: int = _DEFAULT_TILE_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 1st-order token sums, 2nd-moment roofline Gram, and active steps."""
    window_size, num_layers, _ = expert_load_window.shape
    device = expert_load_window.device
    invalid_idx = num_logical_experts
    tile_m_int = max(int(tile_m), 1)
    scatter_idx_base = physical_to_logical.masked_fill(
        physical_to_logical < 0, invalid_idx
    ).long()

    global_sum = torch.zeros(
        (num_layers, num_logical_experts), dtype=torch.int64, device=device
    )
    layer_cost_tot = torch.zeros(num_layers, dtype=torch.float32, device=device)
    active_steps = torch.zeros(num_layers, dtype=torch.float32, device=device)
    gram_acc = torch.zeros(
        (num_layers, num_logical_experts, num_logical_experts),
        dtype=torch.float32,
        device=device,
    )

    for w0 in range(0, window_size, chunk_size):
        w1 = min(w0 + chunk_size, window_size)
        win_chunk = expert_load_window[w0:w1]
        logical_chunk = torch.zeros(
            (w1 - w0, num_layers, invalid_idx + 1),
            dtype=win_chunk.dtype,
            device=device,
        )
        logical_chunk.scatter_add_(
            dim=-1,
            index=scatter_idx_base.unsqueeze(0).expand_as(win_chunk),
            src=win_chunk,
        )
        chunk_le = allreduce_fn([logical_chunk[..., :-1].contiguous()])[0]
        global_sum.add_(chunk_le.sum(dim=0, dtype=torch.int64))

        cost = _roofline_cost(chunk_le, tile_m_int)
        step_tot = cost.sum(dim=-1)
        active_st = torch.where(step_tot > 0, step_tot, float("nan"))
        med_st = torch.nanmedian(active_st, dim=0).values.nan_to_num(nan=0.0)
        step_wt = torch.where(
            step_tot > 0,
            step_tot.clamp_max(2.0 * med_st.clamp_min(1.0)),
            torch.zeros_like(step_tot),
        )
        layer_cost_tot.add_(step_wt.sum(dim=0))
        active_steps.add_((step_tot > 0).sum(dim=0, dtype=torch.float32))
        u_scale = torch.where(
            step_tot > 0,
            torch.sqrt(step_wt) / step_tot.clamp_min(1.0),
            torch.zeros_like(step_tot),
        )
        u_lwe = (cost * u_scale.unsqueeze(-1)).transpose(0, 1).contiguous()
        gram_acc.baddbmm_(u_lwe.transpose(1, 2), u_lwe)

    scale = torch.where(
        layer_cost_tot > 0,
        (float(num_gpus) ** 2) / layer_cost_tot.clamp_min(1.0),
        torch.zeros_like(layer_cost_tot),
    )
    load_gram = gram_acc * scale.view(num_layers, 1, 1)
    load_gram = 0.5 * (load_gram + load_gram.transpose(1, 2))
    return global_sum, load_gram, active_steps.clamp_min(1.0)


def compute_load_gram_from_window_cpu(
    expert_load_window_cpu: torch.Tensor,
    physical_to_logical_cpu: torch.Tensor,
    num_logical_experts: int,
    num_gpus: int,
    cpu_group: object,
    tile_m: int = _DEFAULT_TILE_M,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 1st-order sum, roofline Gram, and active steps off-stream on CPU."""
    window_size, num_layers, num_physical = expert_load_window_cpu.shape
    tile_m_int = max(int(tile_m), 1)
    p2l = physical_to_logical_cpu.to(dtype=torch.long)

    is_bijection = False
    if num_physical == num_logical_experts and bool((p2l >= 0).all()):
        sorted_p2l, inv = torch.sort(p2l, dim=1)
        is_bijection = bool(
            torch.equal(
                sorted_p2l,
                torch.arange(num_logical_experts, dtype=torch.long)
                .unsqueeze(0)
                .expand(num_layers, num_logical_experts),
            )
        )
    if is_bijection:
        win_log = torch.gather(
            expert_load_window_cpu,
            2,
            inv.unsqueeze(0).expand(window_size, num_layers, num_logical_experts),
        ).contiguous()
    else:
        invalid_idx = num_logical_experts
        buf = torch.zeros(
            (window_size, num_layers, invalid_idx + 1),
            dtype=expert_load_window_cpu.dtype,
        )
        idx = (
            p2l.masked_fill(p2l < 0, invalid_idx)
            .unsqueeze(0)
            .expand_as(expert_load_window_cpu)
        )
        buf.scatter_add_(dim=-1, index=idx, src=expert_load_window_cpu)
        win_log = buf[..., :-1].contiguous()

    if cpu_group is not None:
        torch.distributed.all_reduce(win_log, group=cpu_group)

    global_sum = win_log.sum(dim=0, dtype=torch.int64)
    cost = _roofline_cost(win_log, tile_m_int)
    step_tot = cost.sum(dim=-1)
    med_st = torch.zeros(num_layers, dtype=torch.float32)
    for l_idx in range(num_layers):
        col = step_tot[:, l_idx]
        act_mask = col > 0
        if bool(act_mask.any()):
            med_st[l_idx] = col[act_mask].median()

    step_wt = torch.where(
        step_tot > 0,
        step_tot.clamp_max(2.0 * med_st.clamp_min(1.0)),
        torch.zeros_like(step_tot),
    )
    layer_cost_tot = step_wt.sum(dim=0)
    active_steps = (step_tot > 0).sum(dim=0, dtype=torch.float32).clamp_min(1.0)
    u_scale = torch.where(
        step_tot > 0,
        torch.sqrt(step_wt) / step_tot.clamp_min(1.0),
        torch.zeros_like(step_tot),
    )
    u_lwe = (cost * u_scale.unsqueeze(-1)).transpose(0, 1).contiguous()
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
    phy2log: np.ndarray,
    old_phy2log: np.ndarray | None,
    G_phy: np.ndarray,
    G0: np.ndarray,
    num_ranks: int,
) -> np.ndarray:
    num_items = phy2log.shape[0]
    cap = num_items // num_ranks
    valid_old = (
        old_phy2log is not None
        and old_phy2log.shape[0] == num_items
        and not np.any(old_phy2log < 0)
    )
    old_ranks = np.repeat(np.arange(num_ranks, dtype=np.int64), cap)

    if (
        valid_old
        and old_phy2log is not None
        and np.array_equal(phy2log, np.arange(num_items, dtype=np.int64))
        and np.array_equal(np.sort(old_phy2log), phy2log)
    ):
        rank_of = np.empty(num_items, dtype=np.int64)
        rank_of[old_phy2log] = old_ranks
        return rank_of

    rank_of = np.full(num_items, -1, dtype=np.int64)
    counts = np.zeros(num_ranks, dtype=np.int64)
    S = np.zeros((num_items, num_ranks), dtype=np.float64)
    unmatched: list[int] = []

    if valid_old and old_phy2log is not None:
        old_by_log: dict[int, list[int]] = {}
        for pos, log_id in enumerate(old_phy2log.tolist()):
            old_by_log.setdefault(log_id, []).append(int(old_ranks[pos]))
        for p_idx, log_id in enumerate(phy2log.tolist()):
            avail = old_by_log.get(log_id)
            placed = False
            if avail:
                for k, r in enumerate(avail):
                    if counts[r] < cap:
                        rank_of[p_idx] = r
                        counts[r] += 1
                        S[:, r] += G0[:, p_idx]
                        avail.pop(k)
                        placed = True
                        break
            if not placed:
                unmatched.append(p_idx)
        rem = np.asarray(unmatched, dtype=np.int64)
        order = (
            rem[np.argsort(-np.abs(G0[rem]).sum(axis=1), kind="mergesort")]
            if rem.size
            else rem
        )
    else:
        order = np.argsort(-np.diag(G_phy), kind="mergesort")

    for p_idx in order:
        r = int(np.argmin(np.where(counts < cap, S[p_idx], np.inf)))
        rank_of[p_idx] = r
        counts[r] += 1
        S[:, r] += G0[:, p_idx]
    return rank_of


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
    G_phy: np.ndarray, rank_of: np.ndarray, num_ranks: int
) -> float:
    if num_ranks <= 1:
        return 0.0
    total_sq = 0.0
    for r in range(num_ranks):
        idx = np.flatnonzero(rank_of == r)
        if idx.size:
            total_sq += float(G_phy[np.ix_(idx, idx)].sum())
    mean_sq = float(G_phy.sum()) / float(num_ranks * num_ranks)
    return max(total_sq / float(num_ranks) - mean_sq, 0.0)


def _solve_block(
    G_log: np.ndarray,
    weight_log: np.ndarray,
    num_phy: int,
    num_ranks: int,
    old_phy2log: np.ndarray | None,
    min_delta_var: float | None,
    max_swap_divisor: int,
    active_steps: float | None = None,
    scale_factor: float = 1.0,
) -> np.ndarray:
    num_log = G_log.shape[0]
    assert num_phy >= num_log and num_phy % num_ranks == 0
    cap = num_phy // num_ranks
    has_valid_old = (
        old_phy2log is not None
        and old_phy2log.shape[0] == num_phy
        and not np.any(old_phy2log < 0)
    )

    if float(np.abs(G_log).sum()) <= 1e-12:
        if has_valid_old:
            assert old_phy2log is not None
            return old_phy2log.copy()
        return DefaultEplbPolicy.rebalance_experts_hierarchical(
            weight_log[None, :], num_phy, 1, 1, num_ranks
        )[0]

    if num_phy == num_log:
        phy2log = np.arange(num_log, dtype=np.int64)
        G_phy = G_log
    else:
        phy2log_2d, logcnt_2d = DefaultEplbPolicy.replicate_experts(
            weight_log[None, :], num_phy
        )
        phy2log = phy2log_2d[0]
        scale = (1.0 / logcnt_2d[0].astype(np.float64))[phy2log]
        G_phy = G_log[np.ix_(phy2log, phy2log)] * np.outer(scale, scale)

    G0 = G_phy.copy()
    np.fill_diagonal(G0, 0.0)
    G0_f = np.ascontiguousarray(G0, dtype=np.float32)

    rank_init = _init_ranks(phy2log, old_phy2log, G_phy, G0, num_ranks)
    if min_delta_var is not None:
        swap_thresh = float(min_delta_var)
    else:
        n_steps = max(float(active_steps) if active_steps is not None else 64.0, 1.0)
        swap_thresh = (2.0 * scale_factor) / (float(num_phy) * math.sqrt(n_steps))
    best_rank = _steepest_two_opt(
        G0_f,
        rank_init,
        num_ranks=num_ranks,
        max_swaps=max(1, num_phy // max_swap_divisor),
        min_delta_var=swap_thresh,
    )

    if (
        has_valid_old
        and num_phy == num_log
        and np.array_equal(np.sort(old_phy2log), np.arange(num_log, dtype=np.int64))
    ):
        assert old_phy2log is not None
        if np.array_equal(best_rank, rank_init):
            return old_phy2log.copy()
        if min_delta_var is None and active_steps is not None:
            v_old = _placement_variance(G_phy, rank_init, num_ranks)
            v_new = _placement_variance(G_phy, best_rank, num_ranks)
            n_safe = max(float(active_steps), 1.0)
            if v_old - v_new < (scale_factor**2) / n_safe:
                return old_phy2log.copy()

    out_phy2log = np.empty(num_phy, dtype=np.int64)
    for r in range(num_ranks):
        out_phy2log[r * cap : (r + 1) * cap] = phy2log[best_rank == r]
    return out_phy2log


class CovarianceEplbPolicy(AbstractEplbPolicy):
    """Covariance-aware 2nd-order EPLB policy minimizing cross-rank load variance."""

    requires_covariance_stats: ClassVar[bool] = True

    def __init__(
        self,
        min_delta_var: float | None = None,
        max_swap_divisor: int = _DEFAULT_MAX_SWAP_DIVISOR,
    ) -> None:
        self.min_delta_var = float(min_delta_var) if min_delta_var is not None else None
        self.max_swap_divisor = int(max_swap_divisor)

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not isinstance(stats, CovarianceEplbStats):
            return DefaultEplbPolicy().rebalance_experts(
                stats, old_global_expert_indices
            )

        num_replicas = stats.num_replicas
        num_groups = stats.num_groups
        num_nodes = stats.num_nodes
        num_gpus = stats.num_gpus

        weight_np = stats.global_expert_load_window.float().cpu().numpy()
        gram_np = (
            stats.expert_load_gram.float().cpu().numpy().astype(np.float64, copy=False)
        )
        steps_np = (
            stats.active_steps.float().cpu().numpy()
            if stats.active_steps is not None
            else None
        )
        old_phy2log_np = (
            old_global_expert_indices.cpu().numpy()
            if old_global_expert_indices is not None
            else None
        )

        num_layers, num_logical = weight_np.shape
        use_hierarchical = (
            num_nodes > 1
            and num_groups > 1
            and num_groups % num_nodes == 0
            and num_logical % num_groups == 0
            and num_gpus % num_nodes == 0
            and num_replicas % num_nodes == 0
        )

        phy2log_np = np.empty((num_layers, num_replicas), dtype=np.int64)

        if not use_hierarchical:
            for layer_idx in range(num_layers):
                old_l = (
                    old_phy2log_np[layer_idx] if old_phy2log_np is not None else None
                )
                steps_l = float(steps_np[layer_idx]) if steps_np is not None else None
                phy2log_np[layer_idx] = _solve_block(
                    G_log=gram_np[layer_idx],
                    weight_log=weight_np[layer_idx],
                    num_phy=num_replicas,
                    num_ranks=num_gpus,
                    old_phy2log=old_l,
                    min_delta_var=self.min_delta_var,
                    max_swap_divisor=self.max_swap_divisor,
                    active_steps=steps_l,
                )
        else:
            group_size = num_logical // num_groups
            groups_per_node = num_groups // num_nodes
            log_per_node = num_logical // num_nodes
            phy_per_node = num_replicas // num_nodes
            gpus_per_node = num_gpus // num_nodes

            tokens_per_group = weight_np.reshape(
                num_layers, num_groups, group_size
            ).sum(axis=-1)
            group_pack_index, group_rank_in_pack = DefaultEplbPolicy.balanced_packing(
                tokens_per_group, num_nodes
            )
            log2mlog = (
                (
                    (group_pack_index * groups_per_node + group_rank_in_pack)[..., None]
                    * group_size
                )
                + np.arange(group_size, dtype=np.int64)
            ).reshape(num_layers, num_logical)

            mlog2log = np.empty_like(log2mlog)
            mlog2log[np.arange(num_layers)[:, None], log2mlog] = np.arange(
                num_logical, dtype=np.int64
            )

            for layer_idx in range(num_layers):
                old_l = (
                    old_phy2log_np[layer_idx] if old_phy2log_np is not None else None
                )
                steps_l = float(steps_np[layer_idx]) if steps_np is not None else None
                node_min_dv = (
                    self.min_delta_var * (gpus_per_node / num_gpus)
                    if self.min_delta_var is not None
                    else None
                )
                for node_idx in range(num_nodes):
                    log_ids = mlog2log[
                        layer_idx,
                        node_idx * log_per_node : (node_idx + 1) * log_per_node,
                    ]
                    old_sub = None
                    if old_l is not None and old_l.shape[0] == num_replicas:
                        inv_local = {int(g): i for i, g in enumerate(log_ids.tolist())}
                        old_slice = old_l[
                            node_idx * phy_per_node : (node_idx + 1) * phy_per_node
                        ]
                        mapped = [inv_local.get(int(g), -1) for g in old_slice.tolist()]
                        if all(m >= 0 for m in mapped):
                            old_sub = np.asarray(mapped, dtype=np.int64)

                    local_phy2log = _solve_block(
                        G_log=gram_np[layer_idx][np.ix_(log_ids, log_ids)],
                        weight_log=weight_np[layer_idx][log_ids],
                        num_phy=phy_per_node,
                        num_ranks=gpus_per_node,
                        old_phy2log=old_sub,
                        min_delta_var=node_min_dv,
                        max_swap_divisor=self.max_swap_divisor,
                        active_steps=steps_l,
                        scale_factor=gpus_per_node / num_gpus,
                    )
                    phy2log_np[
                        layer_idx,
                        node_idx * phy_per_node : (node_idx + 1) * phy_per_node,
                    ] = log_ids[local_phy2log]

        if (
            old_phy2log_np is not None
            and old_phy2log_np.shape == phy2log_np.shape
            and not np.any(old_phy2log_np < 0)
        ):
            phy2log_np = DefaultEplbPolicy.preserve_intragpu_slots(
                phy2log_np, num_gpus, old_phy2log_np
            )

        return torch.from_numpy(phy2log_np)
