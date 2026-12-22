# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host placement and planning inputs for resident expert replicas."""

import torch

from vllm.utils.torch_utils import PIN_MEMORY

from .policy.covariance import ResidentStats


class ResidentState:
    split_route_cfg: torch.Tensor | None = None

    def __init__(self, host_map: torch.Tensor, num_logical: int, ranks: int):
        self.host_map = host_map
        self.num_logical = num_logical
        self.ranks = ranks
        self.max_splits = host_map.size(1) - num_logical
        mask = self.active_slot_mask = torch.zeros_like(host_map, dtype=torch.bool)
        mask.view(len(host_map), ranks, -1)[:, :, : num_logical // ranks] = True

    def initialize(self, layers, sliding_window, inverse, rank, device):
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

        self.pack = get_split_route_packer()
        self.split_layers = tuple(
            self.pack is not None and not tail and layer.supports_split_route()
            for layer, tail in zip(layers, self.protect)
        )
        if not any(self.split_layers):
            return
        self.ep_rank = rank
        self.split_route_cfg = torch.empty(
            (len(layers), self.host_map.size(1) + 2), dtype=torch.int32, device=device
        )
        self.prepare_lag0(0, inverse)()

    def prepare_lag0(self, start, inverse):
        updates = []
        if self.split_route_cfg is not None:
            for layer, row in enumerate(inverse, start):
                if self.split_layers[layer]:
                    cfg = self.pack(row, self.ranks, self.ep_rank, self.max_splits)
                    dst = self.split_route_cfg[layer]
                    updates.append((dst, cfg.pin_memory() if PIN_MEMORY else cfg))

        def publish():
            for dst, cfg in updates:
                dst.copy_(cfg, non_blocking=True)

        return publish

    def warmup(self, solve) -> None:
        """Compile the resident solver in the policy process."""
        x = torch.zeros(1, 1, self.num_logical, dtype=torch.int32, device="cpu")
        mask = self.active_slot_mask[:1]
        stats = ResidentStats(
            x, mask.size(1), 1, 1, self.ranks, mask, self.plan_m[:1], self.protect[:1]
        )
        solve(stats, self.host_map[:1])
