# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host placement and planning inputs for resident expert replicas."""

import torch

from .policy.covariance import ResidentStats


class ResidentState:
    def __init__(self, host_map: torch.Tensor, num_logical: int, ranks: int):
        self.host_map = host_map
        self.num_logical = num_logical
        self.ranks = ranks
        mask = self.active_slot_mask = torch.zeros_like(host_map, dtype=torch.bool)
        mask.view(len(host_map), ranks, -1)[:, :, : num_logical // ranks] = True

    def initialize(self, layers, sliding_window):
        self.protect = tuple(layer.eplb_protect_tail for layer in layers)
        plan = []
        for layer, tail in zip(layers, self.protect):
            n = layer.max_num_tokens
            tokens = min(sliding_window, n) if tail else n
            plan.append(layer.get_block_m(tokens, for_planning=True))
        self.plan_m = tuple(plan)

    def warmup(self, solve) -> None:
        """Compile the resident solver in the policy process."""
        x = torch.zeros(1, 1, self.num_logical, dtype=torch.int32, device="cpu")
        mask = self.active_slot_mask[:1]
        stats = ResidentStats(
            x, mask.size(1), 1, 1, self.ranks, mask, self.plan_m[:1], self.protect[:1]
        )
        solve(stats, self.host_map[:1])
