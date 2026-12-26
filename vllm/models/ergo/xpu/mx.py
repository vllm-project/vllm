# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 / MXFP8 routed experts of Ergo on XPU on the Triton kernel of
`mx_moe.py`, with bf16 activations.

XPU-only module (no counterpart in `nvidia/` or `amd/`). The vllm-xpu-kernels
experts (`XPUExpertsMxFp4`, `XPUExpertsMxFp8`) run bf16 activations only on
Xe2 / Xe3; elsewhere they quantize them on both GEMMs, unlike the numerics
Ergo's experts were trained for. `ergo_experts_quant_config` gives the MoE
block a copy of the checkpoint's quantization config whose MoE method keeps
the shared weight loading (checkpoint layout, unchanged) and swaps its
experts for `ErgoXpuMxExperts`:

- with `moe_backend="triton"`;
- with `moe_backend="auto"` where `XPUExperts` would quantize the
  activations.
"""

import copy

import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptMxFp8FusedMoE,
)
from vllm.model_executor.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    mxfp8_e4m3_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform

from .mx_moe import mx_moe_launch, mx_moe_w16


class ErgoXpuMxExperts(TritonExperts):
    """MXFP4 / MXFP8 experts on `mx_moe_w16`: `w13` GEMM, activation, `w2`
    GEMM over bf16 activations. Experts trained against MXFP8 activations
    (`qat_activation_key`) get their GEMM1 input rounded to MXFP8 values; the
    GEMM2 input stays bf16. With a `post_gemm2_hook` the unweighted GEMM2
    rows go to the hook route-major, with the caller's `topk_ids`."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        self._round_inputs = moe_config.qat_activation_key == kMxfp8Dynamic

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        # The kernel reads the checkpoint layout.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    @staticmethod
    def supports_lora() -> bool:
        # `apply` adds no LoRA deltas.
        return False

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_xpu()

    @staticmethod
    def _supports_expert_bias() -> bool:
        return False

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
        return weight_key in (kMxfp4Static, kMxfp8Static) and activation_key is None

    @staticmethod
    def _supports_batch_invariance() -> bool:
        # MXFP4 takes the split-dots path for small row blocks and the default
        # path for large ones, which accumulate in a different order.
        return False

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
    ) -> UnfinalizedMoEOutput | None:
        assert hidden_states.is_contiguous() and hidden_states.dim() == 2
        assert hidden_states.dtype in (torch.bfloat16, torch.float16)
        num_experts, num_tokens, n, k, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if global_num_experts == -1:
            global_num_experts = num_experts
        hooked = self._uses_post_gemm2_hook(num_tokens)
        if hooked and (apply_router_weight_on_input or self._lora_context is not None):
            raise NotImplementedError(
                "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
                "router weights on the input nor LoRA."
            )
        if self._round_inputs:
            hidden_states = mxfp8_e4m3_quant_dequant(hidden_states)
        packed = w1.dtype == torch.uint8
        config, split_dots, up_launch, down_launch = mx_moe_launch(
            num_tokens,
            top_k,
            global_num_experts,
            num_experts,
            k,
            w2.shape[2] * (2 if packed else 1),
            packed,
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
        mx_moe_w16(
            hidden_states,
            w1,
            self.w1_scale,
            gate_up,
            sorted_ids,
            expert_ids,
            num_post_padded,
            top_k,
            config,
            split_dots=split_dots,
            tile=up_launch["tile"],
            tuned_td=up_launch["td"],
        )
        self.activation(activation, activated, gate_up.view(-1, n))
        weighted = not (hooked or apply_router_weight_on_input)
        mx_moe_w16(
            activated,
            w2,
            self.w2_scale,
            down,
            sorted_ids,
            expert_ids,
            num_post_padded,
            1,
            config,
            split_dots=split_dots,
            tile=down_launch["tile"],
            tuned_td=down_launch["td"],
            topk_weights=topk_weights.reshape(-1) if weighted else None,
        )
        down = down.view(num_tokens, top_k, k)
        if hooked:
            self._run_post_gemm2_hook(
                route_major_moe_output(down, topk_weights, topk_ids, expert_map),
                output,
            )
        else:
            self._finalize_expert_output(down, output, topk_ids, expert_map)
        return None


def _mx_w16_quant_config(
    weight_dtype: str, w1_scale: torch.Tensor, w2_scale: torch.Tensor
) -> FusedMoEQuantConfig:
    if weight_dtype == "mxfp4":
        return mxfp4_w4a16_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale)
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(),
        _a2=FusedMoEQuantDesc(),
        _w1=FusedMoEQuantDesc(weight_dtype, None, w1_scale),
        _w2=FusedMoEQuantDesc(weight_dtype, None, w2_scale),
    )


class ErgoXpuMxfp4MoEMethod(Mxfp4MoEMethod):
    """`Mxfp4MoEMethod` with `ErgoXpuMxExperts` over the checkpoint layout."""

    def _select_backend(self) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts]]:
        # The XPU backend keeps the checkpoint layout.
        return Mxfp4MoeBackend.XPU, ErgoXpuMxExperts

    def get_fused_moe_quant_config(self, layer) -> FusedMoEQuantConfig:
        return _mx_w16_quant_config(
            "mxfp4", layer.w13_weight_scale, layer.w2_weight_scale
        )


class ErgoXpuMxfp4Config(Mxfp4Config):
    def _make_moe_method(self, moe: FusedMoEConfig) -> FusedMoEMethodBase:
        return ErgoXpuMxfp4MoEMethod(moe)


class ErgoXpuModelOptMxFp8FusedMoE(ModelOptMxFp8FusedMoE):
    """`ModelOptMxFp8FusedMoE` with `ErgoXpuMxExperts` over the checkpoint
    layout. `RoutedExperts.weight_loader` picks the ModelOpt scale loading by
    the quant method's class name, so the name must contain "ModelOpt"."""

    def __init__(
        self, quant_config: ModelOptMxFp8Config, moe_config: FusedMoEConfig
    ) -> None:
        FusedMoEMethodBase.__init__(self, moe_config)
        self.weight_block_size = [1, MXFP8_BLOCK_SIZE]
        self.quant_config = quant_config
        assert quant_config.is_checkpoint_mxfp8_serialized
        self.mxfp8_backend = Fp8MoeBackend.XPU
        self.experts_cls = ErgoXpuMxExperts

    def get_fused_moe_quant_config(self, layer) -> FusedMoEQuantConfig:
        return _mx_w16_quant_config(
            "mxfp8", layer.w13_weight_scale, layer.w2_weight_scale
        )


class ErgoXpuModelOptMxFp8Config(ModelOptMxFp8Config):
    FusedMoEMethodCls = ErgoXpuModelOptMxFp8FusedMoE


def uses_triton_mx_experts(moe_backend: str) -> bool:
    """Whether Ergo's MX experts run on `ErgoXpuMxExperts`: with
    `moe_backend="triton"`, or `"auto"` where `XPUExperts` quantizes the
    activations."""
    # FIXME: drop the "auto" case (back to XPUExperts) once vllm-xpu-kernels
    # has a bf16-activation MXFP4/MXFP8 MoE path on every GPU:
    # https://github.com/vllm-project/vllm-xpu-kernels/issues/778
    return moe_backend == "triton" or (
        moe_backend == "auto" and not XPUExperts._uses_unquantized_inputs()
    )


def ergo_experts_quant_config(
    quant_config: QuantizationConfig | None, moe_backend: str
) -> QuantizationConfig | None:
    """The quantization config of Ergo's routed experts: a copy of an MXFP4
    or ModelOpt MXFP8 config whose MoE method runs `ErgoXpuMxExperts` where
    `uses_triton_mx_experts`, any other config as it is."""
    triton_cls = {
        Mxfp4Config: ErgoXpuMxfp4Config,
        ModelOptMxFp8Config: ErgoXpuModelOptMxFp8Config,
    }.get(type(quant_config))
    if triton_cls is None or not uses_triton_mx_experts(moe_backend):
        return quant_config
    experts_config = copy.copy(quant_config)
    experts_config.__class__ = triton_cls
    return experts_config
