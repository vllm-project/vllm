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
    """Per-layer statistics for covariance planning."""

    expert_load_gram: torch.Tensor
    active_steps: torch.Tensor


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
    return (
        received.unflatten(0, (ranks, local))
        .sum(dim=0, dtype=window.dtype)
        .transpose(0, 1)
    )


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
    return (
        gathered.unflatten(0, (ranks, rows)).transpose(0, 1).flatten(0, 1)[:num_layers]
    )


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
    copies = (
        window.new_tensor(route_copies[owned]).view(1, -1, 1) if route_copies else 1
    )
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

    active_steps = (step_tot > 0).sum(dim=0).clamp_min_(1)
    cost.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    features = cost.transpose(0, 1).contiguous()
    gram = torch.bmm(features.transpose(1, 2), features)
    gram.mul_((num_gpus**2 / layer_tot.clamp_min(1.0))[:, None, None])
    return (gram + gram.transpose(1, 2)).mul_(0.5), active_steps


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
        gram, steps = _load_gram(
            logical,
            ctx.num_gpus,
            ctx.tile_m or _DEFAULT_TILE_M,
            len(old_map_cpu),
            owned,
            ctx.route_copies,
        )
        del logical

        stats = CovarianceEplbStats(
            load,
            ctx.num_replicas,
            ctx.num_groups,
            ctx.num_nodes,
            ctx.num_gpus,
            gram,
            steps,
        )
        if not shard:
            return WindowPlan(solve(stats, old), load)

        # policy_process imports the policy registry.
        from ..policy_process import EplbPolicyProcessError

        error = None
        try:
            local = solve(stats, old) if len(old) else old
        except EplbPolicyProcessError as exc:
            # Even a closing child must let peers finish the gather.
            error = exc
            local = torch.full_like(old, -1)
        full = gather_layer_shards(
            torch.cat((local, load), dim=1), len(old_map_cpu), group
        )
        if error is not None:
            raise error
        if (full[: group.size(), 0] < 0).any():
            return None
        new_map, logical_load = full.chunk(2, dim=1)
        return WindowPlan(new_map.contiguous(), logical_load.contiguous())


def _solve_layer(
    gram: np.ndarray,
    old: np.ndarray,
    num_ranks: int,
    active_steps: int,
) -> np.ndarray:
    num_experts = len(old)
    rank = np.empty(num_experts, dtype=np.int64)
    rank[old] = np.arange(num_experts) // (num_experts // num_ranks)

    off_diag = gram.astype(np.float32)
    np.fill_diagonal(off_diag, 0.0)
    cost = np.empty((num_experts, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        cost[:, r] = off_diag[:, rank == r].sum(axis=1)

    # A pair's cost delta contributes 2 / num_ranks times as much to variance.
    swap_thresh = 2.0 / (num_experts * math.sqrt(active_steps))
    threshold = min(-0.5 * num_ranks * swap_thresh, -1e-7)
    # Keep Numba out of startup for policies that never swap experts.
    from .covariance_swap import swap_experts

    best = swap_experts(off_diag, cost, rank.copy(), num_experts // 2, threshold)
    if np.array_equal(best, rank):
        return old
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
        if (
            not isinstance(stats, CovarianceEplbStats)
            or old_global_expert_indices is None
            or (old_global_expert_indices < 0).any()
        ):
            return DefaultEplbPolicy().rebalance_experts(
                stats, old_global_expert_indices
            )

        old = old_global_expert_indices.numpy()
        result = np.empty_like(old)
        for layer, gram in enumerate(stats.expert_load_gram.numpy()):
            result[layer] = _solve_layer(
                gram,
                old[layer],
                stats.num_gpus,
                int(stats.active_steps[layer]),
            )
        return torch.from_numpy(result)
