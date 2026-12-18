# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 wide residual streams on Intel XPU (unfused write, read and RMSNorm)."""

from typing import NamedTuple

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm


class WideResidualReadout(nn.Module):
    """Mixes the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float())
        return torch.matmul(factors.to(residuals.dtype), residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(self.read(hidden_states).to(norm.weight.dtype))


WideReadResult = tuple[torch.Tensor | None, torch.Tensor | QuantizedActivation]


class WideRead(NamedTuple):
    """A read+norm of the streams, and the linear it feeds if pre-quantized."""

    readout: WideResidualReadout
    norm: RMSNorm
    linear: nn.Module | None = None
    store_normed: bool = True


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from the residual streams and writes its output."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)

    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads(hidden_states, reads, (self, update, extra_update))


def wide_reads(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    write: tuple[WideResidualConnection, torch.Tensor, torch.Tensor | None]
    | None = None,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    """Optional write, then one read + RMSNorm per entry of `reads`."""
    if write is not None:
        connection, update, extra_update = write
        if extra_update is not None:
            update = update + extra_update
        streams = connection.write(streams, update)
    normed = [read.readout.read_normed(streams, read.norm) for read in reads]
    return streams, tuple((x, x) for x in normed)
