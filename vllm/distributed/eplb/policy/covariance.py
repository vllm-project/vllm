# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spread experts that are busy in the same steps across EP ranks."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from .abstract import AbstractEplbPolicy, EplbStats, WindowContext, WindowPlan
from .default import DefaultEplbPolicy

_DEFAULT_TILE_M = 32


@dataclass(slots=True)
class CovarianceEplbStats(EplbStats):
    expert_load_gram: torch.Tensor
    threshold: torch.Tensor


@dataclass(slots=True)
class ResidentStats(EplbStats):
    """Global logical history and active hosts of the layers owned by this rank."""

    active: torch.Tensor
    plan_m: tuple[int, ...]
    protect: tuple[bool, ...]


def _sum_layer_shards(window: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Send each layer to its owner without materializing a full reduced window."""
    ranks = group.size()
    by_layer = window.transpose(0, 1)
    shards = [by_layer[i::ranks] for i in range(ranks)]
    sizes = [len(shard) for shard in shards]
    local = sizes[group.rank()]
    received = window.new_empty((ranks * local, *by_layer.shape[1:]))
    dist.all_to_all_single(
        received, torch.cat(shards), input_split_sizes=sizes, group=group
    )
    received = received.unflatten(0, (ranks, local))
    return received.sum(0, dtype=window.dtype).transpose(0, 1)


def gather_layer_shards(
    values: torch.Tensor, num_layers: int, group: dist.ProcessGroup
) -> torch.Tensor:
    """Undo strided layer sharding, including a partially filled final row."""
    ranks = group.size()
    rows = math.ceil(num_layers / ranks)
    padded = values.new_zeros((rows, values.shape[1]))
    padded[: len(values)] = values
    gathered = values.new_empty((ranks * rows, values.shape[1]))
    dist.all_gather_single(gathered, padded, group=group)
    by_rank = gathered.unflatten(0, (ranks, rows))
    return by_rank.transpose(0, 1).flatten(0, 1)[:num_layers]


def _load_gram(
    window: torch.Tensor,
    num_gpus: int,
    tile_m: int,
    num_layers: int,
    owned: slice,
    route_copies: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode step-weighted variance for any placement as a single Gram per layer."""
    # Deduplicate TP observations before rounding to occupied tiles.
    copies = window.new_tensor(route_copies[owned])[:, None] if route_copies else 1
    if tile_m == 1:
        cost = window.float() / copies
    else:
        tile = tile_m * copies
        cost = torch.where(window > 0, 1 + (window + tile - 1) // tile, 0).float()
    step_tot = cost.sum(dim=-1)
    if window.size(1) == num_layers:
        layer_tot = step_tot.sum(dim=0)
    else:
        # Match the unsharded FP32 reduction order even above 2**24 tiles.
        padded = step_tot.new_zeros((len(window), num_layers))
        padded[:, owned] = step_tot
        layer_tot = padded.sum(dim=0)[owned]

    cost.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    features = cost.transpose(0, 1).contiguous()
    gram = torch.bmm(features.transpose(1, 2), features)
    gram.mul_((num_gpus**2 / layer_tot.clamp_min(1.0))[:, None, None])
    # A pair's cost delta contributes 2 / num_gpus times as much to variance.
    steps = (step_tot > 0).sum(0).clamp_min_(1).tolist()
    experts = window.size(2)
    gains = [-0.5 * num_gpus * (2.0 / (experts * math.sqrt(n))) for n in steps]
    return (gram + gram.transpose(1, 2)).mul_(0.5), gram.new_tensor(
        gains, dtype=torch.float64
    )


class CovarianceWindowPlanner:
    """Reduce physical counts and send only CPU statistics to the solver."""

    def supports(self, ctx: WindowContext) -> bool:
        return (
            ctx.num_replicas == ctx.num_logical
            and ctx.num_replicas % ctx.num_gpus == 0
            and (
                ctx.num_nodes == 1 or (ctx.single_nvlink_domain and ctx.num_groups == 1)
            )
        )

    def plan(
        self,
        window_cpu: torch.Tensor,
        old_map_cpu: torch.Tensor,
        *,
        ctx: WindowContext,
        group: dist.ProcessGroup,
        solve: Callable[[EplbStats, torch.Tensor], torch.Tensor],
    ) -> WindowPlan | None:
        shard = (
            ctx.is_async
            and ctx.policy_type is CovarianceEplbPolicy
            and ctx.single_nvlink_domain
            and ctx.num_groups == 1
            and ctx.num_gpus > 1
            and not ctx.fault_tolerant
            and not ctx.elastic
        )
        owned = slice(group.rank(), None, group.size()) if shard else slice(None)
        old = old_map_cpu[owned].contiguous()
        if shard:
            window_cpu = _sum_layer_shards(window_cpu, group)

        # Ignore inactive physical slots during a placement transition.
        logical = window_cpu.new_zeros((*window_cpu.shape[:2], ctx.num_logical + 1))
        indices = old.masked_fill(old < 0, ctx.num_logical)
        logical.scatter_add_(-1, indices.expand_as(window_cpu), window_cpu)
        del window_cpu
        logical = logical[..., :-1].contiguous()
        if not shard:
            dist.all_reduce(logical, group=group)
        load = logical.sum(dim=0, dtype=torch.int64)
        tile = ctx.tile_m or _DEFAULT_TILE_M
        inputs = _load_gram(
            logical, ctx.num_gpus, tile, len(old_map_cpu), owned, ctx.route_copies
        )
        del logical
        stats = CovarianceEplbStats(
            load, ctx.num_replicas, ctx.num_groups, ctx.num_nodes, ctx.num_gpus, *inputs
        )
        if not shard:
            return WindowPlan(solve(stats, old), load)

        full = solve_shards(stats, old, load, solve, group, len(old_map_cpu))
        if full is None:
            return None
        new_map, logical_load = full.chunk(2, dim=1)
        return WindowPlan(new_map.contiguous(), logical_load.contiguous())


def solve_shards(
    stats: EplbStats,
    old: torch.Tensor,
    load: torch.Tensor,
    solve: Callable[[EplbStats, torch.Tensor], torch.Tensor],
    group: dist.ProcessGroup,
    num_layers: int,
) -> torch.Tensor | None:
    """Gather each owner's placement and logical totals, including empty shards."""
    # policy_process imports the policy registry.
    from ..policy_process import EplbPolicyProcessError

    error = None
    width = old.size(1) * (2 if isinstance(stats, ResidentStats) else 1)
    try:
        local = solve(stats, old) if len(old) else old.new_empty((0, width))
    except EplbPolicyProcessError as exc:
        # Even a closing child must let peers finish the gather.
        error = exc
        local = old.new_full((len(old), width), -1)
    full = gather_layer_shards(torch.cat((local, load), 1), num_layers, group)
    if error is not None:
        raise error
    if (full[: group.size(), 0] < 0).any():
        return None
    return full


def _solve_layer(
    gram: np.ndarray, old: np.ndarray, num_ranks: int, threshold: float
) -> np.ndarray:
    if not (math.isfinite(threshold) and threshold < 0):
        return old.copy()
    num_experts = len(old)
    rank = np.empty(num_experts, dtype=np.int64)
    rank[old] = np.arange(num_experts) // (num_experts // num_ranks)

    off_diag = gram.astype(np.float32)
    np.fill_diagonal(off_diag, 0.0)
    cost = np.empty((num_experts, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        cost[:, r] = off_diag[:, rank == r].sum(axis=1)

    # Keep Numba out of startup for policies that never swap experts.
    from .covariance_swap import swap_experts

    cutoff = min(threshold, -1e-7)
    best = swap_experts(off_diag, cost, rank.copy(), num_experts // 2, cutoff)
    moved = best != rank
    # Leave stationary experts in their slots and fill vacancies in logical ID order.
    incoming = np.flatnonzero(moved)
    order = np.argsort(best[incoming], kind="stable")
    out = old.copy()
    out[moved[old]] = incoming[order]
    return out


class CovarianceEplbPolicy(AbstractEplbPolicy):
    """Reduce simultaneous expert load via capacity-preserving pair swaps."""

    window_planner = CovarianceWindowPlanner()
    gates_itself = True

    def preserves_single_replica_permutation(self, ctx: WindowContext) -> bool:
        planner = self.window_planner
        return planner is not None and planner.supports(ctx)

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = old_global_expert_indices
        if isinstance(stats, ResidentStats):
            from .resident import solve_resident

            assert indices is not None
            result, active = solve_resident(
                stats.global_expert_load_window.numpy(),
                indices.numpy(),
                stats.active.numpy(),
                stats.plan_m,
                stats.protect,
                stats.num_gpus,
            )
            # The policy process returns one CPU tensor.
            return torch.cat((torch.from_numpy(result), torch.from_numpy(active)), 1)
        if (
            not isinstance(stats, CovarianceEplbStats)
            or indices is None
            or (indices < 0).any()
        ):
            return DefaultEplbPolicy().rebalance_experts(stats, indices)

        old = indices.numpy()
        result = np.empty_like(old)
        for layer, gram in enumerate(stats.expert_load_gram.numpy()):
            result[layer] = _solve_layer(
                gram, old[layer], stats.num_gpus, float(stats.threshold[layer])
            )
        return torch.from_numpy(result)
