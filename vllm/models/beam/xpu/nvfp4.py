# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt NVFP4 routed experts of Beam on XPU.

XPU-only module (no counterpart in `nvidia/` or `amd/`). vLLM has no native
NVFP4 MoE kernel for XPU, and on XPU `ModelOptNvFp4Config.get_quant_method`
refuses the automatic NVFP4 MoE choice (the emulation backend, not validated
there). Beam's MoE block runs its experts on the NVFP4 W4A16 Triton kernel of
`nvfp4_moe.py` instead:

- `beam_nvfp4_quant_config` gives the block a `ModelOptNvFp4Config` whose
  MoE method is `BeamXpuModelOptNvFp4FusedMoE`;
- that method takes the shared ModelOpt weight loading and the weight handling
  of the `emulation` backend (checkpoint layout: packed e2m1 weights, e4m3
  block scales and the fp32 per-expert `weight_scale_2`, unchanged) and swaps
  its experts for `BeamXpuNvfp4Experts`.

The NVFP4 (W4A4) checkpoint quantizes the expert activations to NVFP4 (static
`input_scale`); here they stay bf16 (W4A16), a higher precision than the
checkpoint's recipe, and the input scales are unused. That is an activation
quantization fallback: it warns, and `VLLM_STRICT_QUANT_SCHEME=1` forbids it.
"""

import copy
import dataclasses

import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4Static,
)

from .nvfp4_moe import nvfp4_moe_config, nvfp4_moe_w4a16, use_nvfp4_moe_td


class BeamXpuNvfp4Experts(Nvfp4QuantizationEmulationTritonExperts):
    """NVFP4 experts on `nvfp4_moe_w4a16`: `w13` GEMM, activation, `w2` GEMM
    with the routing weights applied to its fp32 accumulator, over bf16
    activations. The path (split-dots or default), the launch config and the
    weight loads come from `nvfp4_moe_config` / `use_nvfp4_moe_td`."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        # The emulation experts' state, without their dequantize-on-the-fly
        # warning: the block scales are read by the kernel, not by
        # `TritonExperts.apply`.
        TritonExperts.__init__(self, moe_config, quant_config)
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale
        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None
        self.quantization_emulation = True

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kNvfp4Static, None)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert w1.dtype == torch.uint8 and w2.dtype == torch.uint8
        assert hidden_states.is_contiguous() and hidden_states.dim() == 2
        assert hidden_states.dtype in (torch.bfloat16, torch.float16)
        num_experts, num_tokens, n, k, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = num_experts
        config, split_dots = nvfp4_moe_config(
            num_tokens,
            top_k,
            global_num_experts,
            num_experts,
            k,
            use_nvfp4_moe_td(w1, split_dots=True),
        )
        gate_up = _resize_cache(workspace2, (num_tokens, top_k, n))
        activated = _resize_cache(
            workspace13,
            (num_tokens * top_k, self.adjust_N_for_activation(n, activation)),
        )
        down = _resize_cache(workspace2, (num_tokens * top_k, 1, k))
        sorted_ids, expert_ids, num_post_padded = moe_align_block_size(
            topk_ids, config["BLOCK_SIZE_M"], global_num_experts, expert_map
        )
        nvfp4_moe_w4a16(
            hidden_states,
            w1,
            self.w1_scale_val,
            self.quant_config.g1_alphas,
            gate_up,
            sorted_ids,
            expert_ids,
            num_post_padded,
            top_k,
            config,
            split_dots=split_dots,
        )
        self.activation(activation, activated, gate_up.view(-1, n))
        nvfp4_moe_w4a16(
            activated,
            w2,
            self.w2_scale_val,
            self.quant_config.g2_alphas,
            down,
            sorted_ids,
            expert_ids,
            num_post_padded,
            1,
            config,
            split_dots=split_dots,
            topk_weights=(
                None if apply_router_weight_on_input else topk_weights.reshape(-1)
            ),
        )
        self.moe_sum(down.view(num_tokens, top_k, k), output)


class BeamXpuModelOptNvFp4FusedMoE(ModelOptNvFp4FusedMoE):
    """`ModelOptNvFp4FusedMoE` with the `emulation` backend's weight handling
    and `BeamXpuNvfp4Experts` as its experts.

    `RoutedExperts.weight_loader` picks the ModelOpt scale loading by the
    quant method's class name, so the name must contain "ModelOpt"."""

    def __init__(
        self,
        quant_config: ModelOptNvFp4Config,
        moe_config: FusedMoEConfig,
        scale_encoding: str | None = None,
    ) -> None:
        if quant_config.moe_activation_override is not None:
            raise NotImplementedError(
                "Beam on XPU runs its NVFP4 experts with bf16 activations; "
                "NVFP4 activation overrides are not supported."
            )
        if moe_config.moe_backend != "auto":
            raise NotImplementedError(
                "Beam on XPU runs its NVFP4 experts on its own W4A16 Triton "
                f"kernel; --moe-backend={moe_config.moe_backend} is not "
                "supported (leave it unset)."
            )
        if quant_config.quant_method != "NVFP4":
            raise NotImplementedError(
                "Beam on XPU runs ModelOpt NVFP4 (W4A4) experts only; "
                f"{quant_config.quant_method} is not supported."
            )
        # `get_quant_method` refuses the automatic NVFP4 MoE choice on XPU, so
        # the emulation backend is asked for, keeping the layer's config.
        super().__init__(
            quant_config,
            dataclasses.replace(moe_config, moe_backend="emulation"),
            scale_encoding,
        )
        self.moe = moe_config
        assert self.nvfp4_backend == NvFp4MoeBackend.EMULATION
        supported, reason = BeamXpuNvfp4Experts.is_supported_config(
            BeamXpuNvfp4Experts,
            moe_config,
            kNvfp4Static,
            kNvfp4Dynamic,
            moe_config.activation_format,
        )
        if not supported:
            raise NotImplementedError(f"Beam NVFP4 experts on XPU: {reason}.")
        self.experts_cls = BeamXpuNvfp4Experts


class BeamXpuModelOptNvFp4Config(ModelOptNvFp4Config):
    """`ModelOptNvFp4Config` whose routed experts use
    `BeamXpuModelOptNvFp4FusedMoE`."""

    FusedMoEMethodCls = BeamXpuModelOptNvFp4FusedMoE


def beam_nvfp4_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """The quantization config of Beam's routed experts on XPU: a
    `BeamXpuModelOptNvFp4Config` copy of a ModelOpt NVFP4 config, any other
    config as it is."""
    if type(quant_config) is not ModelOptNvFp4Config:
        return quant_config
    beam_config = copy.copy(quant_config)
    beam_config.__class__ = BeamXpuModelOptNvFp4Config
    return beam_config
