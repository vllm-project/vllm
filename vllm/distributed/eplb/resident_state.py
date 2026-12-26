# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident expert weights, active routes and split dispatch."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

from vllm.utils.torch_utils import PIN_MEMORY

from .policy.resident import ResidentStats

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.model_executor.models.interfaces import MixtureOfExperts

    from .eplb_state import EplbModelState


class ResidentState:
    local_descriptors: torch.Tensor | None = None

    def __init__(
        self,
        model: "MixtureOfExperts",
        initial: Sequence[int],
        ranks: int,
        rank: int,
        model_config: "ModelConfig",
        *,
        local_dispatch: bool,
    ):
        self.ranks = ranks
        self.rank = rank
        self.max_splits = model.num_redundant_experts
        self.num_logical = model.num_logical_experts
        layers = model.moe_layers
        if self.max_splits > self.num_logical:
            raise ValueError("Resident EPLB allows at most one spare per expert")

        # The standard loader puts logical expert p % E in slot p.
        self.host_map = torch.tensor(initial, device="cpu").repeat(len(layers), 1)
        self.active_slot_mask = torch.zeros_like(self.host_map, dtype=torch.bool)
        self.active_slot_mask[:, : self.num_logical] = True
        self.local_dispatch = local_dispatch
        if local_dispatch:
            if not layers or not all(hasattr(layer, "eplb_plan_m") for layer in layers):
                raise ValueError("Resident TP8 requires Inkling FP8")
            self.protect = (False,) * len(layers)
            self.plan_m = tuple(layer.eplb_plan_m for layer in layers)
            return

        if not all(hasattr(layer, "eplb_protect_tail") for layer in layers):
            raise ValueError("Resident EPLB requires DeepSeek-V4.1 with native MegaMoE")
        self.protect = tuple(layer.eplb_protect_tail for layer in layers)
        plan = []
        for layer, row, tail in zip(layers, self.host_map, self.protect):
            layer.resident_local_experts = row.view(ranks, -1)[rank]
            n = layer.max_num_tokens
            tokens = min(model_config.hf_text_config.sliding_window, n) if tail else n
            plan.append(layer.get_block_m(tokens, for_planning=True))
        self.plan_m = tuple(plan)

    def maps(
        self, physical: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .eplb_state import compute_logical_maps

        # Dormant copies are migration sources only.
        return compute_logical_maps(
            physical.masked_fill(~active, -1),
            self.num_logical,
            max_replicas=2 if self.max_splits else 1,
        )

    def bind_split_routes(
        self, model: "MixtureOfExperts", inverse: torch.Tensor, load: torch.Tensor
    ) -> torch.Tensor | None:
        if self.local_dispatch:
            from .local_dispatch import bind_local_dispatch, pack_local_split_descriptor

            if self.max_splits:
                self.width = model.num_local_physical_experts
                self.local_descriptors = torch.stack(
                    [pack_local_split_descriptor(row, self.width) for row in inverse]
                ).to(load.device)
            for i, layer in enumerate(model.moe_layers):
                state = layer.eplb_state
                assert state is not None
                mapping = state.logical_to_physical_map
                if self.local_descriptors is not None:
                    mapping = self.local_descriptors[i]
                assert mapping is not None
                bind_local_dispatch(layer, mapping, self.rank)
            # Local dispatch observes the shared recording flag itself.
            return None

        if (self.ranks, self.num_logical, self.max_splits) != (8, 384, 16):
            return None
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
            get_split_route_packer,
        )

        pack = get_split_route_packer()
        if pack is None:
            return None
        self.pack = pack
        split_load = None
        for i, layer in enumerate(model.moe_layers):
            if self.protect[i] or not layer.supports_split_route():
                continue
            state = layer.eplb_state
            assert state is not None
            cfg = pack(inverse[i], self.ranks, self.rank, self.max_splits)
            state.split_route_cfg = cfg.to(load.device)
            state.split_recv_stats = load[i].view(self.ranks, -1)[self.rank]
            split_load = load
        return split_load

    def stats(
        self, history: torch.Tensor, topology: tuple[int, int, int, int]
    ) -> ResidentStats:
        return ResidentStats(
            history, *topology, self.active_slot_mask, self.plan_m, self.protect
        )

    def warmup(self, solve: Callable) -> None:
        """Compile both Numba kernels in the policy process before serving."""
        x = torch.zeros(1, 1, self.num_logical, dtype=torch.int32, device="cpu")
        mask = self.active_slot_mask[:1]
        stats = ResidentStats(
            x, mask.size(1), 1, 1, self.ranks, mask, self.plan_m[:1], self.protect[:1]
        )
        solve(stats, self.host_map[:1])

    def prepare(
        self,
        ms: "EplbModelState",
        layer: int,
        physical: torch.Tensor,
        active: torch.Tensor,
    ) -> Callable[[], None]:
        """Stage routes on the worker even when only the active mask changes."""
        inverse, counts = self.maps(physical, active)
        state = ms.model.moe_layers[layer].eplb_state
        assert state is not None
        dst = state.split_route_cfg
        if self.local_descriptors is not None:
            from .local_dispatch import pack_local_split_descriptor

            dst = self.local_descriptors[layer]
            cfg = pack_local_split_descriptor(inverse, self.width)
        elif dst is not None:
            cfg = self.pack(inverse, self.ranks, self.rank, self.max_splits)
        if PIN_MEMORY:
            if dst is not None:
                cfg = cfg.pin_memory()
            physical = physical.pin_memory()
            inverse, counts = inverse.pin_memory(), counts.pin_memory()

        def publish() -> None:
            self.host_map[layer].copy_(physical)
            self.active_slot_mask[layer].copy_(active)
            ms.physical_to_logical_map[layer].copy_(physical, non_blocking=True)
            ms.logical_to_physical_map[layer].copy_(inverse, non_blocking=True)
            ms.logical_replica_count[layer].copy_(counts, non_blocking=True)
            if dst is not None:
                dst.copy_(cfg, non_blocking=True)

        return publish
