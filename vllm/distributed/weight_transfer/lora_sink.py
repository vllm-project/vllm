# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from typing import Any

import torch

from vllm.lora.request import _TensorLoRARequest


class LoRAWeightSink(torch.nn.Module):
    """Weight update target that collects one LoRA adapter's tensors on CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.lora_adapter: dict[str, Any] = {}
        self.tensors: dict[str, torch.Tensor] = {}

    def start(self, lora_adapter: dict[str, Any]) -> None:
        self.lora_adapter = lora_adapter
        self.tensors = {}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        for name, tensor in weights:
            # Copy now: engines reuse IPC and NCCL buffers once this returns.
            self.tensors[name] = tensor.detach().to("cpu", copy=True)
            loaded.add(name)
        return loaded

    def to_lora_request(self) -> _TensorLoRARequest:
        spec, tensors, self.tensors = self.lora_adapter, self.tensors, {}
        return _TensorLoRARequest(
            lora_name=spec["lora_name"],
            lora_int_id=spec["lora_int_id"],
            lora_path=spec["lora_path"],
            load_inplace=True,
            is_3d_lora_weight=spec.get("is_3d_lora_weight", False),
            _lora_tensors=tensors,
            _peft_config=spec["peft_config"],
        )
