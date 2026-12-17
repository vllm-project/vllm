# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from torch import nn

from vllm.config import ActivationMonitorConfig, VllmConfig
from vllm.model_executor.models.interfaces import supports_eagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    resolve_eagle3_aux_layers,
    verify_supports_aux_hidden_states_over_pp,
)


def set_activation_monitor_aux_layers(
    model: nn.Module, vllm_config: VllmConfig
) -> tuple[list[int], list[int] | None]:
    assert (cfg := vllm_config.activation_monitor_config) is not None
    if not supports_eagle3(model):
        raise ValueError(f"{type(model).__name__} does not expose aux states")
    num_layers = vllm_config.model_config.hf_text_config.num_hidden_layers
    monitor_layers = tuple(sorted(cfg.spec.tap_layers(num_layers)))
    drafter: list[int] | None = None
    spec_cfg = vllm_config.speculative_config
    if spec_cfg is not None and spec_cfg.uses_aux_hidden_states:
        drafter = sorted(set(resolve_eagle3_aux_layers(model, spec_cfg)))
    layers = tuple(sorted(set(monitor_layers) | set(drafter or ())))
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        verify_supports_aux_hidden_states_over_pp(model, "activation_monitor")
    model.set_aux_hidden_state_layers(layers)
    idx = {layer: i for i, layer in enumerate(layers)}
    return (
        [idx[layer] for layer in monitor_layers],
        None if drafter is None else [idx[layer] for layer in drafter],
    )


def load_linear_probe(
    config: ActivationMonitorConfig,
    hidden_size: int,
    num_hidden_layers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    spec = config.spec
    aux_layers = tuple(sorted(spec.tap_layers(num_hidden_layers)))
    tensors = safetensors.torch.load_file(
        str(Path(config.model).expanduser() / spec.weights)
    )
    n_out = len(spec.outputs)
    bias = tensors.get("bias", torch.zeros(n_out, dtype=torch.float32))
    # "model.final_residual" maps to layer index num_hidden_layers.
    raw_weights = [tensors.get(f"layers.{layer}.weight") for layer in aux_layers]
    if tuple(bias.shape) != (n_out,) or any(
        w is None or tuple(w.shape) != (n_out, hidden_size) for w in raw_weights
    ):
        raise ValueError("Activation monitor weights do not match config or model")
    weights = [w for w in raw_weights if w is not None]
    if any(
        not t.is_floating_point() or not torch.isfinite(t).all()
        for t in (bias, *weights)
    ):
        raise ValueError("Activation monitor weights must be finite floating-point")
    return torch.cat([w.t() for w in weights]).float().to(device), (
        bias.float().to(device)
    )


class ActivationMonitorRunner:
    def __init__(self, model: nn.Module, vllm_config: VllmConfig, device: torch.device):
        assert (cfg := vllm_config.activation_monitor_config) is not None
        self.aux_indices, self.drafter_aux_indices = set_activation_monitor_aux_layers(
            model, vllm_config
        )
        hf = vllm_config.model_config.hf_text_config
        self.weight, self.bias = load_linear_probe(
            cfg, hf.hidden_size, hf.num_hidden_layers, device
        )
        self.scored_req_ids: set[str] = set()

    def add_request(self, req_id: str, params: SamplingParams | None) -> None:
        if params and params.return_activation_scores:
            self.scored_req_ids.add(req_id)

    def remove_request(self, req_id: str) -> None:
        self.scored_req_ids.discard(req_id)

    def drafter_aux_hidden_states(
        self, aux_hidden_states: list[torch.Tensor] | None
    ) -> list[torch.Tensor] | None:
        if aux_hidden_states is None or self.drafter_aux_indices is None:
            return None
        return [aux_hidden_states[i] for i in self.drafter_aux_indices]

    def score(
        self, aux_hidden_states: list[torch.Tensor] | None, batch: InputBatch
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        if not self.scored_req_ids or self.scored_req_ids.isdisjoint(batch.req_ids):
            return None
        assert aux_hidden_states is not None
        taps = [aux_hidden_states[i][batch.logits_indices] for i in self.aux_indices]
        with torch.autocast(self.weight.device.type, enabled=False):
            x = (taps[0] if len(taps) == 1 else torch.cat(taps, dim=-1)).float()
            scores = torch.addmm(self.bias, x, self.weight)
        return scores, batch.cu_num_logits_np.copy()
