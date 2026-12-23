# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident slots, logical load history and split dispatch for covariance EPLB."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.utils.torch_utils import PIN_MEMORY

from .policy.abstract import WindowContext, WindowPlan
from .policy.covariance import ResidentStats, _sum_layer_shards, solve_shards

if TYPE_CHECKING:
    from .eplb_state import EplbModelState


@dataclass(slots=True)
class ResidentPlan(WindowPlan):
    active: torch.Tensor


class ResidentState:
    split_route_cfg: torch.Tensor | None = None

    def __init__(self, host_map: torch.Tensor, num_logical: int, ranks: int):
        self.host_map = host_map
        self.num_logical = num_logical
        self.ranks = ranks
        self.max_splits = host_map.size(1) - num_logical
        mask = self.active_slot_mask = torch.zeros_like(host_map, dtype=torch.bool)
        mask.view(len(host_map), ranks, -1)[:, :, : num_logical // ranks] = True

    def maps(self, physical: torch.Tensor, active: torch.Tensor):
        from .eplb_state import compute_logical_maps

        # Dormant copies are legal migration sources, never routing destinations.
        return compute_logical_maps(
            physical.masked_fill(~active, -1), self.num_logical, max_replicas=2
        )

    def bind(self, layers, sliding_window, inverse, rank, load) -> None:
        self.protect = tuple(layer.eplb_protect_tail for layer in layers)
        plan = []
        for layer, tail in zip(layers, self.protect):
            n = layer.max_num_tokens
            tokens = min(sliding_window, n) if tail else n
            plan.append(layer.get_block_m(tokens, for_planning=True))
        self.plan_m = tuple(plan)

        if (self.ranks, self.num_logical, self.max_splits) != (8, 384, 16):
            return
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            get_split_route_packer,
        )

        pack = get_split_route_packer()
        if pack is None:
            return
        self.pack = pack
        self.split_layers = tuple(
            i
            for i, layer in enumerate(layers)
            if not self.protect[i] and layer.supports_split_route()
        )
        if not self.split_layers:
            return
        self.ep_rank = rank
        self.split_route_cfg = torch.empty(
            (len(layers), self.host_map.size(1) + 2),
            dtype=torch.int32,
            device=load.device,
        )
        for i in self.split_layers:
            state = layers[i].eplb_state
            state.split_route_cfg = self.split_route_cfg[i]
            state.split_recv_stats = load[i].view(self.ranks, -1)[rank]
        self.prepare_lag0(0, inverse)()

    def prepare_lag0(self, start: int, inverse: torch.Tensor) -> Callable[[], None]:
        updates = []
        if self.split_route_cfg is not None:
            for i in self.split_layers:
                if start <= i < start + len(inverse):
                    cfg = self.pack(
                        inverse[i - start], self.ranks, self.ep_rank, self.max_splits
                    )
                    updates.append(
                        (
                            self.split_route_cfg[i],
                            cfg.pin_memory() if PIN_MEMORY else cfg,
                        )
                    )

        def publish():
            for dst, cfg in updates:
                dst.copy_(cfg, non_blocking=True)

        return publish

    def fold(self, sample: torch.Tensor, ms: "EplbModelState") -> None:
        # Fold under the pre-commit map. The ring never needs a slot permutation.
        sample.zero_().scatter_add_(1, ms.physical_to_logical_map, ms.expert_load_pass)

    def prepare(
        self,
        ms: "EplbModelState",
        start: int,
        physical: torch.Tensor,
        active: torch.Tensor,
    ) -> Callable[[], None]:
        """Stage a whole batch on the worker, including mask-only changes."""
        rows = slice(start, start + len(physical))
        mask = active[rows]
        inverse, counts = self.maps(physical, mask)
        publish_routes = self.prepare_lag0(start, inverse)
        if PIN_MEMORY:
            inverse, counts = inverse.pin_memory(), counts.pin_memory()

        def publish() -> None:
            self.host_map[rows].copy_(physical)
            self.active_slot_mask[rows].copy_(mask)
            ms.physical_to_logical_map[rows].copy_(physical, non_blocking=True)
            ms.logical_to_physical_map[rows].copy_(inverse, non_blocking=True)
            ms.logical_replica_count[rows].copy_(counts, non_blocking=True)
            publish_routes()

        return publish

    def plan(
        self,
        window_cpu: torch.Tensor,
        old_map_cpu: torch.Tensor,
        *,
        ctx: WindowContext,
        group: torch.distributed.ProcessGroup,
        solve: Callable,
    ) -> ResidentPlan | None:
        # Each step is scored independently, so the logical ring needs no rotation.
        owned = slice(group.rank(), None, group.size())
        history = _sum_layer_shards(window_cpu, group)
        stats = ResidentStats(
            history.contiguous(),
            ctx.num_replicas,
            ctx.num_groups,
            ctx.num_nodes,
            self.ranks,
            self.active_slot_mask[owned].contiguous(),
            self.plan_m[owned],
            self.protect[owned],
        )
        load = history.sum(0, dtype=torch.int64)
        full = solve_shards(
            stats, old_map_cpu[owned].contiguous(), load, solve, group, len(old_map_cpu)
        )
        if full is None:
            return None
        width = ctx.num_replicas
        mapping, active, totals = full.split((width, width, self.num_logical), dim=1)
        return ResidentPlan(mapping.contiguous(), totals.contiguous(), active.bool())

    def warmup(self, solve: Callable) -> None:
        """Compile the resident solver in the policy process."""
        x = torch.zeros(1, 1, self.num_logical, dtype=torch.int32, device="cpu")
        mask = self.active_slot_mask[:1]
        stats = ResidentStats(
            x, mask.size(1), 1, 1, self.ranks, mask, self.plan_m[:1], self.protect[:1]
        )
        solve(stats, self.host_map[:1])
