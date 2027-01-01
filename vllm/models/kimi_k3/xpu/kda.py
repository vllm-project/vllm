# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA layer for Kimi-K3 on XPU with residual sequence parallelism."""

import torch
from einops import rearrange

from vllm.config import VllmConfig
from vllm.models.common.ops.xpu.ag_gemm import get_ag_gemm
from vllm.models.common.ops.xpu.gemm_rs import get_gemm_rs
from vllm.models.kimi_k3.nvidia import kda as nvidia_kda
from vllm.models.kimi_k3.xpu.ops.sequence_parallel import (
    get_full_num_tokens,
    is_residual_sp_active,
    kimi_residual_sp_enabled,
)
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig


class KimiK3DeltaAttention(nvidia_kda.KimiK3DeltaAttention):
    def __init__(
        self, config: KimiLinearConfig, vllm_config: VllmConfig, prefix: str = ""
    ) -> None:
        super().__init__(config, vllm_config, prefix=prefix)
        self.ag_gemm = self.gemm_rs = None
        if kimi_residual_sp_enabled(vllm_config):
            self.ag_gemm = get_ag_gemm(self.in_proj_qkvgfab)
            self.gemm_rs = get_gemm_rs(self.o_proj)

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        sp_active = self.gemm_rs is not None and is_residual_sp_active()
        if sp_active:
            # The AG-GEMM yields every token: the conv and recurrent state need them.
            num_tokens = get_full_num_tokens()
            projected_qkvgfab = self.ag_gemm(hidden_states, num_tokens)
        else:
            num_tokens = hidden_states.size(0)
            projected_qkvgfab = self.in_proj_qkvgfab(hidden_states)[0]
        split_sizes = [
            3 * self.local_projection_size,
            self.local_projection_size,
            self.head_dim,
            self.local_num_heads,
        ]
        if self.in_proj_padding:
            split_sizes.append(self.in_proj_padding)
        mixed_qkv, g_proj_states, f_a, beta = projected_qkvgfab.split(
            split_sizes, dim=-1
        )[:4]
        g1 = self.f_b_proj(f_a)[0]

        beta = beta.unsqueeze(0)
        g1 = rearrange(g1, "n (h d) -> 1 n h d", d=self.head_dim)
        g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=self.head_dim)
        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
        )
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        if sp_active:
            return self.gemm_rs(core_attn_out)
        return self.o_proj(core_attn_out)[0]
