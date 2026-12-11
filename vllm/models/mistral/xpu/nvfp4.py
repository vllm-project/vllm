# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt NVFP4 routed experts of Mistral Large 4 on XPU.

XPU-only module (no counterpart in `nvidia/` or `amd/`): an experts class and
a MoE method that plug the XPU NVFP4 W4A16 kernel into ModelOpt's NVFP4 MoE
path, and a config wrapper for ModelOpt `MIXED_PRECISION` checkpoints.

vLLM has no native NVFP4 MoE backend for XPU, and the shared `emulation`
backend dequantizes the experts in a generic Triton kernel. The ML4 MoE
block runs its NVFP4 experts on the NVFP4 W4A16 Triton kernel of
`ops/nvfp4_moe.py` instead:

- `mistral_nvfp4_quant_config` gives the block a
  `MistralXpuModelOptMixedPrecisionConfig` copy of the checkpoint's
  `ModelOptMixedPrecisionConfig`, whose routed experts with `quant_algo`
  `NVFP4` get `MistralXpuModelOptNvFp4FusedMoE` under `--moe-backend auto`
  (every other layer, every layer under an explicit `--moe-backend`, and
  experts requantized by an online `--quantization-config` resolve as in the
  shared config);
- that method takes the shared ModelOpt weight handling of the `emulation`
  backend (checkpoint layout: packed e2m1 weights, e4m3 block scales and the
  fp32 per-expert `weight_scale_2`, unchanged) and swaps its experts for
  `MistralXpuNvfp4Experts`.

The checkpoint quantizes the expert activations to NVFP4 (static
`input_scale`); here they stay bf16 (W4A16), a higher precision than the
checkpoint's recipe, and the input scales are unused.
"""

import copy
import dataclasses

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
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
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.online.requantization import (
    is_requantization_source,
)
from vllm.models.mistral.xpu.ops.nvfp4_moe import (
    nvfp4_moe_config,
    nvfp4_moe_w4a16,
    use_nvfp4_moe_td,
)

logger = init_logger(__name__)


class MistralXpuNvfp4Experts(Nvfp4QuantizationEmulationTritonExperts):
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
            use_nvfp4_moe_td(w1),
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


class MistralXpuModelOptNvFp4FusedMoE(ModelOptNvFp4FusedMoE):
    """`ModelOptNvFp4FusedMoE` with the `emulation` backend's weight handling
    and `MistralXpuNvfp4Experts` as its experts.

    The class name must contain `ModelOpt`: `RoutedExperts.weight_loader`
    selects the ModelOpt loading of the expert scales (per-tensor
    `weight_scale_2` / `input_scale`, block `weight_scale`) by that substring
    of the method's class name."""

    def __init__(
        self,
        quant_config: ModelOptNvFp4Config,
        moe_config: FusedMoEConfig,
        scale_encoding: str | None = None,
    ) -> None:
        if quant_config.moe_activation_override is not None:
            raise NotImplementedError(
                "Mistral Large 4 on XPU runs its NVFP4 experts with bf16 "
                "activations; NVFP4 activation overrides are not supported."
            )
        if moe_config.swiglu_limit is not None:
            raise NotImplementedError(
                "The XPU NVFP4 experts of Mistral Large 4 do not clamp the "
                "gate/up activations (swiglu_limit)."
            )
        # Select the emulation backend explicitly (the shared oracle has no
        # automatic NVFP4 MoE choice on XPU), keeping the layer's config.
        super().__init__(
            quant_config,
            dataclasses.replace(moe_config, moe_backend="emulation"),
            scale_encoding,
        )
        self.moe = moe_config
        assert self.nvfp4_backend == NvFp4MoeBackend.EMULATION
        self.experts_cls = MistralXpuNvfp4Experts
        logger.info_once(
            "Mistral Large 4 NVFP4 experts on XPU: W4A16 Triton kernel (bf16 "
            "activations; the checkpoint's NVFP4 activation scales are unused)."
        )


class MistralXpuModelOptMixedPrecisionConfig(ModelOptMixedPrecisionConfig):
    """`ModelOptMixedPrecisionConfig` whose routed experts with `quant_algo`
    `NVFP4` use `MistralXpuModelOptNvFp4FusedMoE` (with the shared config's NVFP4
    sub-config) under `--moe-backend auto`; every other layer resolves as in
    the shared config. An explicit `--moe-backend` is the user's choice of
    the shared NVFP4 MoE backend (e.g. `emulation`), so it resolves as in the
    shared config too."""

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if (
            isinstance(layer, RoutedExperts)
            and layer.moe_config.moe_backend == "auto"
            and not is_requantization_source()
            and not self.is_layer_excluded(prefix)
            and self._resolve_quant_algo(prefix) == "NVFP4"
        ):
            return MistralXpuModelOptNvFp4FusedMoE(
                quant_config=self.nvfp4_config,
                moe_config=layer.moe_config,
                scale_encoding=self._resolve_layer_field(
                    prefix, "weight_scale_encoding"
                ),
            )
        return super().get_quant_method(layer, prefix)


def mistral_nvfp4_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """The quantization config of the ML4 routed experts on XPU: a
    `MistralXpuModelOptMixedPrecisionConfig` copy of a ModelOpt mixed-precision
    config, any other config as it is.

    The copy is shallow and taken when the MoE block is built, after the
    model has mapped the config's layer names (`_map_quant_config_layers`)."""
    if type(quant_config) is not ModelOptMixedPrecisionConfig:
        return quant_config
    mistral_config = copy.copy(quant_config)
    mistral_config.__class__ = MistralXpuModelOptMixedPrecisionConfig
    return mistral_config
