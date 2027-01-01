# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA wrapper for Kimi-K3 on XPU."""

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    KimiK3MergedQKVGateLinear,
)
from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
)
from vllm.models.common.ops.xpu.ag_gemm import get_ag_gemm
from vllm.models.common.ops.xpu.gemm_rs import get_gemm_rs
from vllm.models.kimi_k3.xpu.ops.sequence_parallel import (
    get_full_num_tokens,
    is_residual_sp_active,
    kimi_residual_sp_enabled,
)


class KimiK3MultiHeadLatentAttentionWrapper(MultiHeadLatentAttentionWrapper):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._qkv_gate_fused = isinstance(
            self.fused_qkv_a_proj, KimiK3MergedQKVGateLinear
        )
        self.ag_gemm = self.gemm_rs = None
        if kimi_residual_sp_enabled(get_current_vllm_config()):
            self.gemm_rs = get_gemm_rs(self.o_proj)
            if self.q_lora_rank is not None:
                self.ag_gemm = get_ag_gemm(self.fused_qkv_a_proj)

    def get_input_quant_key(self) -> QuantKey | None:
        consumers = (
            [self.fused_qkv_a_proj]
            if self.q_lora_rank is not None
            else [self.kv_a_proj_with_mqa, self.q_proj]
        )
        if self.g_proj is not None:
            consumers.append(self.g_proj)
        if any(layer is None for layer in consumers):
            return None
        keys = [get_input_quant_key(layer) for layer in consumers if layer is not None]
        return keys[0] if all(key == keys[0] for key in keys) else None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
        llama_4_scaling: torch.Tensor | None = None,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        sp_active = is_residual_sp_active()
        if sp_active and self.ag_gemm is None:
            hidden_states = sp_all_gather(hidden_states)[: get_full_num_tokens()]
        num_tokens = (
            hidden_states.orig_shape[0]
            if isinstance(hidden_states, QuantizedActivation)
            else get_full_num_tokens()
            if sp_active
            else hidden_states.shape[0]
        )
        gate = None

        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None, (
                "fused_qkv_a_proj is required when q_lora_rank is not None"
            )
            assert self.q_a_layernorm is not None, (
                "q_a_layernorm is required when q_lora_rank is not None"
            )
            assert self.q_b_proj is not None, (
                "q_b_proj is required when q_lora_rank is not None"
            )

            if sp_active:
                qkv_lora = self.ag_gemm(hidden_states, num_tokens)
            else:
                qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            if self._qkv_gate_fused:
                qkv_lora, gate = qkv_lora.split(
                    [
                        self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
                        self.num_heads * self.v_head_dim,
                    ],
                    dim=-1,
                )
            q_c, kv_lora = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            kv_c, k_pe = kv_lora.split(
                [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
            )
            q_proj_input = self.q_a_layernorm(q_c)
            kv_c_normed = self.kv_a_layernorm(kv_c)
            q_proj_layer = self.q_b_proj
        else:
            assert self.kv_a_proj_with_mqa is not None, (
                "kv_a_proj_with_mqa is required when q_lora_rank is None"
            )
            assert self.q_proj is not None, (
                "q_proj is required when q_lora_rank is None"
            )
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)[0]
            kv_c, k_pe = kv_lora.split(
                [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
            )
            kv_c_normed = self.kv_a_layernorm(kv_c)
            q_proj_layer = self.q_proj
            q_proj_input = hidden_states

        # Add head dim of 1 to k_pe.
        k_pe = k_pe.unsqueeze(1)

        output_shape = (num_tokens, self.num_heads * self.v_head_dim)

        q = q_proj_layer(q_proj_input)[0]
        q = q.view(-1, self.num_heads, self.qk_head_dim)

        if llama_4_scaling is not None:
            q *= llama_4_scaling

        attn_out = self.mla_attn(
            q,
            kv_c_normed,
            k_pe,
            output_shape=output_shape,
        )

        if self.g_proj is not None:
            gate = self.g_proj(hidden_states)[0]
        if gate is not None:
            attn_out = attn_out * gate.sigmoid()

        if skip_o_proj:  # the specialized decode runs o_proj in its kernel
            return attn_out
        if sp_active:
            return self.gemm_rs(attn_out)
        return self.o_proj(attn_out)[0]
