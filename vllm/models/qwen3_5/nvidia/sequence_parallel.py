# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.models.common.ops.nvidia.sequence_parallel_linear import (
    can_use_cuda_sp_fusion,
    cuda_sp_linear_forward,
)
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
)


def _sp_gather_input_forward(
    layer: nn.Module, sp_num_tokens: Callable[[], int | None]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Gather the GDN input once for both input projections."""
    layer_forward = layer.forward

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = sp_num_tokens()
        if num_tokens is not None:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        return layer_forward(hidden_states)

    return forward


def _use_residual_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether dense Qwen3.5 may shard its residual stream; other setups run
    plain TP."""
    parallel_config = vllm_config.parallel_config
    compilation_config = vllm_config.compilation_config
    speculative_config = vllm_config.speculative_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_text"
        and vllm_config.model_config.dtype == torch.bfloat16
        and vllm_config.quant_config is None
        and compilation_config.mode == CompilationMode.NONE
        and compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        and not parallel_config.use_ubatching
        # LoRA wrappers bypass the base linear's patched `forward`.
        and vllm_config.lora_config is None
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
        and not envs.VLLM_BATCH_INVARIANT
    )


class ResidualSPModelMixin:
    """Residual SP state for a dense Qwen3.5 decoder stack. Call
    `_init_residual_sp` after `make_layers`, and `_update_residual_sp` at the
    start of every forward."""

    layers: nn.ModuleList
    start_layer: int
    end_layer: int

    def _init_residual_sp(self, vllm_config: VllmConfig) -> None:
        self.use_residual_sequence_parallel = _use_residual_sequence_parallel(
            vllm_config
        )
        self.residual_sp_min_tokens = envs.VLLM_RESIDUAL_SP_MIN_TOKENS
        # Token count of the in-flight forward while it runs residual SP.
        self.residual_sp_num_tokens: int | None = None
        if self.use_residual_sequence_parallel:
            self._install_residual_sp()

    def _install_residual_sp(self) -> None:
        """Install adapters at the boundaries of the sharded residual stream."""
        use_fusion = can_use_cuda_sp_fusion()
        sp_num_tokens = lambda: self.residual_sp_num_tokens  # noqa: E731
        for layer in self.layers[self.start_layer : self.end_layer]:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.forward = _sp_gather_input_forward(
                    layer.linear_attn, sp_num_tokens
                )
                attn_linears = [layer.linear_attn.out_proj]
            else:
                attn_linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
            for linear in (*attn_linears, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                linear.forward = cuda_sp_linear_forward(  # type: ignore[method-assign,assignment]
                    linear, sp_num_tokens, use_fusion=use_fusion
                )

    def _update_residual_sp(self, num_tokens: int) -> None:
        """Decide whether this forward runs residual SP."""
        active = is_sequence_parallel_active(
            self.use_residual_sequence_parallel,
            num_tokens,
            self.residual_sp_min_tokens,
        )
        self.residual_sp_num_tokens = num_tokens if active else None
