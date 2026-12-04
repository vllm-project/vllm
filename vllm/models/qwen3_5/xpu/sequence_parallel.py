# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
)
from vllm.models.common.ops.sequence_parallel_linear import (
    BF16SPLinearKernel,
    SPLinearKernel,
    sp_linear_forward,
)


class XPUBF16SPLinearKernel(BF16SPLinearKernel):
    # Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather
    # wins from 512 tokens per rank.
    all_gather_min_tokens = 512


# Priority order: new quant formats add their kernels ahead of the generic one.
_SP_LINEAR_KERNELS: tuple[type[SPLinearKernel], ...] = (
    XPUBF16SPLinearKernel,
    SPLinearKernel,
)


def _use_residual_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether dense Qwen3.5 may shard its residual stream; other setups run
    plain TP."""
    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_text"
        and vllm_config.compilation_config.mode == CompilationMode.NONE
        # LoRA wrappers bypass the base linear's patched `forward`.
        and vllm_config.lora_config is None
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
        and not envs.VLLM_BATCH_INVARIANT
    )


SPForward = Callable[..., Any]


def _sp_gather_input_forward(
    layer: nn.Module, sp_num_tokens: Callable[[], int | None]
) -> SPForward:
    """Gather the GDN input once for both input projections."""
    layer_forward = layer.forward

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = sp_num_tokens()
        if num_tokens is not None:
            hidden_states = sp_all_gather(hidden_states)[:num_tokens]
        return layer_forward(hidden_states)

    return forward


def _sp_forward(layer: nn.Module, sp_num_tokens: Callable[[], int | None]) -> None:
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    if "forward" in vars(layer):
        raise ValueError(f"SP forward already installed for {type(layer).__name__}")

    forward: SPForward
    if isinstance(layer, (ColumnParallelLinear, RowParallelLinear)):
        forward = sp_linear_forward(layer, sp_num_tokens, _SP_LINEAR_KERNELS)
    elif isinstance(layer, QwenGatedDeltaNetAttention):
        forward = _sp_gather_input_forward(layer, sp_num_tokens)
    else:
        raise TypeError(f"Unsupported SP layer: {type(layer).__name__}")
    layer.forward = forward  # type: ignore[method-assign]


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
        compilation_config = vllm_config.compilation_config
        # Graph capture and replay run at sizes up to the largest capture size;
        # SP stays off there so captured graphs never see a sharded stream.
        max_graph_tokens = (
            compilation_config.max_cudagraph_capture_size or 0
            if compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            else 0
        )
        self.residual_sp_min_tokens = max(
            envs.VLLM_RESIDUAL_SP_MIN_TOKENS, max_graph_tokens + 1
        )
        # Token count of the in-flight forward while it runs residual SP.
        self.residual_sp_num_tokens: int | None = None
        if self.use_residual_sequence_parallel:
            self._install_residual_sp()

    def _install_residual_sp(self) -> None:
        """Install adapters at the boundaries of the sharded residual stream."""
        sp_num_tokens = lambda: self.residual_sp_num_tokens  # noqa: E731
        for layer in self.layers[self.start_layer : self.end_layer]:
            if layer.layer_type == "linear_attention":
                attn_modules = [layer.linear_attn, layer.linear_attn.out_proj]
            else:
                attn_modules = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
            for module in (*attn_modules, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                _sp_forward(module, sp_num_tokens)

    def _update_residual_sp(self, num_tokens: int) -> None:
        """Decide whether this forward runs residual SP."""
        active = is_sequence_parallel_active(
            self.use_residual_sequence_parallel,
            num_tokens,
            self.residual_sp_min_tokens,
        )
        self.residual_sp_num_tokens = num_tokens if active else None
