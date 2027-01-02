# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feedback gate that mixes the Cosmos4 loop layers' input and output states."""

import torch
from torch import nn


class Cosmos4LoopFeedback(nn.Module):
    def __init__(self, hidden_size: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden_size, rank, bias=False)
        self.forget_proj = nn.Linear(rank, hidden_size, bias=False)
        self.gain_proj = nn.Linear(rank, hidden_size, bias=False)

    def forward(self, anchor: torch.Tensor, first_core: torch.Tensor) -> torch.Tensor:
        z = anchor.float()
        delta = first_core.float() - z
        z_norm = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        delta_norm = delta * torch.rsqrt(
            delta.square().mean(-1, keepdim=True) + self.eps
        )
        u = self.down_proj(
            torch.cat((z_norm, delta_norm), dim=-1).to(self.down_proj.weight.dtype)
        )
        forget = self.forget_proj(u).float().tanh()
        gain = self.gain_proj(u).float().tanh()
        return ((1.0 - forget) * z + gain * delta).to(anchor.dtype)
