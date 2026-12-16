# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from .abstract import AbstractEplbPolicy, CovarianceEplbStats, EplbStats
from .default import DefaultEplbPolicy

if TYPE_CHECKING:
    from vllm.config import ParallelConfig

_DEFAULT_TILE_M = 32
_PAYBACK_TOKENS_PER_EXPERT = 1500.0


def infer_load_duplication(model: object, parallel_config: ParallelConfig) -> int:
    """Count TP copies of each recorded token for the payback forecast."""
    # Kimi K3 and DeepSeek V4 can shard MegaMoE input even with DP=1.
    layers = getattr(model, "moe_mlp_layers", None)
    if layers and getattr(layers[0], "use_sequence_parallel", False):
        return 1
    if parallel_config.use_sequence_parallel_moe:
        return 1
    return parallel_config.tensor_parallel_size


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


def _sum_layer_shards(
    window: torch.Tensor, group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """Send each layer to its owner without materializing a full reduced window."""
    ranks = group.size()
    by_layer = window.transpose(0, 1)
    shards = [by_layer[i::ranks] for i in range(ranks)]
    sizes = [len(shard) for shard in shards]
    local = sizes[group.rank()]
    received = window.new_empty((ranks * local, *by_layer.shape[1:]))
    torch.distributed.all_to_all_single(
        received, torch.cat(shards), input_split_sizes=sizes, group=group
    )
    return (
        received.unflatten(0, (ranks, local))
        .sum(dim=0, dtype=window.dtype)
        .transpose(0, 1)
    )


def gather_layer_shards(
    values: torch.Tensor,
    num_layers: int,
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    """Undo strided layer sharding, including a partially filled final row."""
    ranks = group.size()
    rows = math.ceil(num_layers / ranks)
    padded = values.new_zeros((rows, values.shape[1]))
    padded[: len(values)] = values
    gathered = values.new_empty((ranks * rows, values.shape[1]))
    torch.distributed.all_gather_single(gathered, padded, group=group)
    return (
        gathered.unflatten(0, (ranks, rows)).transpose(0, 1).flatten(0, 1)[:num_layers]
    )


def reduce_window_totals(
    load_sum: torch.Tensor,
    active_steps: torch.Tensor,
    group: torch.distributed.ProcessGroup,
) -> tuple[int, int]:
    """Recover the full-window forecast even when ranks own unequal layer counts."""
    totals = torch.stack((load_sum.sum(), active_steps.sum(dtype=torch.int64)))
    torch.distributed.all_reduce(totals, group=group)
    return int(totals[0]), int(totals[1])


def compute_load_gram_from_window(
    expert_load_window_cpu: torch.Tensor,
    physical_to_logical_cpu: torch.Tensor,
    num_logical_experts: int,
    num_gpus: int,
    cpu_group: torch.distributed.ProcessGroup | None,
    tile_m: int = _DEFAULT_TILE_M,
    *,
    shard_layers: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Form local Grams, optionally partitioning the layers across ranks."""
    all_layers = expert_load_window_cpu.shape[1]
    owned = None
    if shard_layers:
        assert cpu_group is not None and cpu_group.size() == num_gpus
        expert_load_window_cpu = _sum_layer_shards(expert_load_window_cpu, cpu_group)
        owned = slice(cpu_group.rank(), None, num_gpus)
        physical_to_logical_cpu = physical_to_logical_cpu[owned]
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
    del buf
    if not shard_layers and cpu_group is not None:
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

    del win_log
    step_tot = cost.sum(dim=-1)
    if owned is None:
        layer_cost_tot = step_tot.sum(dim=0)
    else:
        # Match the unsharded FP32 reduction order even above 2**24 tiles.
        padded = step_tot.new_zeros((window_size, all_layers))
        padded[:, owned] = step_tot
        layer_cost_tot = padded.sum(dim=0)[owned]
    active_steps = (step_tot > 0).sum(dim=0, dtype=torch.float32).clamp_min(1.0)
    cost.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    u_lwe = cost.transpose(0, 1).contiguous()
    gram_acc = torch.bmm(u_lwe.transpose(1, 2), u_lwe)
    scale = torch.where(
        layer_cost_tot > 0,
        (float(num_gpus) ** 2) / layer_cost_tot.clamp_min(1.0),
        torch.zeros_like(layer_cost_tot),
    )
    gram_acc.mul_(scale[:, None, None])
    load_gram = (gram_acc + gram_acc.transpose(1, 2)).mul_(0.5)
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

    from .covariance_swap import swap_experts

    rank_of = rank_of_init.copy()
    S = np.zeros((num_items, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        S[:, r] = G0_f[:, rank_of == r].sum(axis=1)

    half_thresh = min(-0.5 * num_ranks * min_delta_var, -1e-7)
    return swap_experts(G0_f, S, rank_of, max_swaps, half_thresh)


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
    *,
    preserve_slots: bool = False,
) -> np.ndarray:
    num_log = G_log.shape[0]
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
    v_old = None
    if (
        has_old_bijection
        and active_steps is not None
        and expected_rank_tokens is not None
    ):
        # Any nontrivial capacity-preserving swap moves at least two experts.
        # Even perfect balance cannot save more than the entire old deviation.
        v_old = _placement_variance(G_log, rank_init, num_ranks)
        if expected_rank_tokens * math.sqrt(v_old) <= 2 * _PAYBACK_TOKENS_PER_EXPERT:
            assert old_phy2log is not None
            return old_phy2log.copy()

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
            if v_old is None:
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

        if preserve_slots:
            # Fill vacated slots in rank order, then logical ID order, matching
            # the general slot-preservation pass for a bijective placement.
            moved = best_rank != rank_init
            incoming = np.flatnonzero(moved)
            order = np.argsort(best_rank[incoming], kind="stable")
            out = old_phy2log.copy()
            out[moved[old_phy2log]] = incoming[order]
            return out

    out = np.argsort(best_rank, kind="stable")
    if preserve_slots and old_phy2log is not None:
        return DefaultEplbPolicy.preserve_intragpu_slots(
            out[None], num_ranks, old_phy2log[None]
        )[0]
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
            or (
                stats.num_nodes > 1
                and (not stats.single_nvlink_domain or stats.num_groups != 1)
            )
            or stats.num_replicas % stats.num_gpus != 0
        ):
            return DefaultEplbPolicy().rebalance_experts(
                stats, old_global_expert_indices
            )

        gram_np = stats.expert_load_gram.float().cpu().numpy()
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
            if stats.global_window_totals is None:
                total_hits = float(stats.global_expert_load_window.sum().item())
                layer_steps = float(steps_np.sum())
            else:
                total_hits, layer_steps = stats.global_window_totals
            denom = float(max(stats.load_duplication, 1) * stats.num_gpus)
            expected_rank_tokens = (total_hits / denom) * (
                float(stats.step_interval) / max(layer_steps, 1.0)
            )

        phy2log_np = np.empty((num_layers, num_logical), dtype=np.int64)
        preserve_slots = (
            old_np is not None
            and old_np.shape == phy2log_np.shape
            and not np.any(old_np < 0)
        )
        for layer_idx in range(num_layers):
            phy2log_np[layer_idx] = _solve_layer(
                gram_np[layer_idx].astype(np.float64),
                old_np[layer_idx] if old_np is not None else None,
                stats.num_gpus,
                float(steps_np[layer_idx]) if steps_np is not None else None,
                expected_rank_tokens,
                preserve_slots=preserve_slots,
            )
        return torch.from_numpy(phy2log_np)
