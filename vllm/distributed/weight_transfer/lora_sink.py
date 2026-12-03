# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Mapping
from typing import Any

import pybase64 as base64
import torch
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from vllm.lora.request import _TensorLoRARequest


def encode_lora_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, str]:
    """Encode LoRA tensors as an `update_info` that needs no weight transfer
    engine: base64 safetensors, which unlike pickle cannot run code."""
    # Fresh copies, as safetensors refuses tensors that share storage.
    cpu = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in tensors.items()}
    return {"safetensors_b64": base64.b64encode(safetensors_save(cpu)).decode()}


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

    def load_encoded(self, update_info: dict[str, Any]) -> bool:
        """Load an `encode_lora_tensors` payload; False if it is not one."""
        if "safetensors_b64" not in update_info:
            return False
        data = base64.b64decode(update_info["safetensors_b64"], validate=True)
        # Clone: the loaded tensors alias the read-only request bytes.
        self.tensors.update((k, v.clone()) for k, v in safetensors_load(data).items())
        return True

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
