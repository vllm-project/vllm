# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo norm weights: checkpoint `.scale` weights and the gated residual
coefficients.

XPU copy of `nvidia/norm.py`, unchanged.
"""

import torch
from torch import nn


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's `<name>.scale`."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    """Coefficients of `sigmoid(s) * branch + sqrt(1 - sigmoid(s)²) * residual`,
    which `residual_norm` applies."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.empty(hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        scale = self.scale.data.float()
        sigmoid = torch.sigmoid(scale)
        # Copy in place so CUDA graphs captured at cold start keep reading
        # valid buffer addresses after a reload.
        # The large-scale form avoids the cancellation in 1 - sigmoid².
        residual = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )
        self.branch_coefficient.copy_(sigmoid)
        self.residual_coefficient.copy_(residual)
