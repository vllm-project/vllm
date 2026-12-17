# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import safetensors.torch
import torch
from torch import nn

from vllm.config.activation_monitor import ActivationMonitorConfig, ProbeSpec


class ActivationMonitor(nn.Module):
    def __init__(
        self,
        spec: ProbeSpec,
        weight: torch.Tensor,
        bias: torch.Tensor,
        aux_layers: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.spec = spec
        self.aux_layers = aux_layers
        self.register_buffer("weight", weight.float(), persistent=False)
        self.register_buffer("bias", bias.float(), persistent=False)

    @torch.inference_mode()
    def forward(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        with torch.autocast(aux_hidden_states[0].device.type, enabled=False):
            x = torch.stack(aux_hidden_states, dim=1).flatten(1).float()
            return torch.addmm(self.bias, x, self.weight)


def load_activation_monitor(
    config: ActivationMonitorConfig,
    hidden_size: int,
    num_hidden_layers: int,
    device: torch.device,
) -> ActivationMonitor:
    spec = config.spec
    aux_layers = tuple(sorted(spec.tap_layers(num_hidden_layers)))
    path = Path(config.model).expanduser() / spec.weights
    tensors = safetensors.torch.load_file(str(path))
    n_out = len(spec.outputs)
    bias = tensors.get("bias", torch.zeros(n_out, dtype=torch.float32))
    weights = [tensors.get(f"layers.{layer}.weight") for layer in aux_layers]
    if tuple(bias.shape) != (n_out,) or any(
        w is None or tuple(w.shape) != (n_out, hidden_size) for w in weights
    ):
        raise ValueError("Activation monitor weights do not match config or model")
    checked = [bias, *(w for w in weights if w is not None)]
    if any(
        not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in checked
    ):
        raise ValueError("Activation monitor weights must be finite floating-point")
    weight = torch.cat([w.t() for w in checked[1:]])
    return ActivationMonitor(spec, weight, bias, aux_layers).to(device)
