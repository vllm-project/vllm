# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional XPU setup for the upstream MiniCPM5 model."""

from vllm.config import VllmConfig
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.models.minicpm5_moe.nvidia.model import (
    MiniCPM5MoEForCausalLM as _UpstreamMiniCPM5MoEForCausalLM,
)

from .specialized_decode.config import requested


class MiniCPM5MoEForCausalLM(_UpstreamMiniCPM5MoEForCausalLM, WeightReloadValidator):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if requested(vllm_config):
            self.get_model_state_cls = _get_xpu_model_state_cls

    def validate_weight_reload(self) -> None:
        # Captured graphs retain the native decoder's prepared weights.
        if getattr(self.model, "specialized_decode", None) is not None:
            raise NotImplementedError(
                "Reloading weights with MiniCPM5 XPU mono is unsupported"
            )


def _get_xpu_model_state_cls():
    from .model_state import MiniCPM5XpuModelState

    return MiniCPM5XpuModelState
