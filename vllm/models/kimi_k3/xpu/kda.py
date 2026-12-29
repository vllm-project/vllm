# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA layer for Kimi-K3 on XPU with residual sequence parallelism."""

import torch

from vllm.config import VllmConfig
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
)
from vllm.models.common.ops.xpu.gemm_rs import get_gemm_rs
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.xpu.ops.sequence_parallel import (
    get_full_num_tokens,
    is_residual_sp_active,
    kimi_residual_sp_enabled,
)
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig


class KimiK3XpuDeltaAttention(KimiK3DeltaAttention):
    def __init__(
        self, config: KimiLinearConfig, vllm_config: VllmConfig, prefix: str = ""
    ) -> None:
        super().__init__(config, vllm_config, prefix=prefix)
        self.gemm_rs = (
            get_gemm_rs(self.o_proj) if kimi_residual_sp_enabled(vllm_config) else None
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        # The conv and recurrent state need every token of a sequence.
        if is_residual_sp_active():
            hidden_states = sp_all_gather(hidden_states)[: get_full_num_tokens()]
        return super().forward(hidden_states, positions)

    def _o_proj(self, core_attn_out: torch.Tensor) -> torch.Tensor:
        if self.gemm_rs is not None and is_residual_sp_active():
            return self.gemm_rs(core_attn_out)
        return super()._o_proj(core_attn_out)
