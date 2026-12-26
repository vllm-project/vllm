# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OCP MX quantization emulation for MoE.

This file implements OCP MX (MXFP4/MXFP6) emulation for MoE in case the
hardware used does not natively support OCP MX MoE.

Weights are dequantized on the fly during each forward, we fall back to calling
`TritonExperts` using BF16, and fake OCP MX quantize-dequantize
is applied on activations via `moe_kernel_quantize_input`.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
    can_dequant_routed_mxfp4,
    dedup_routed_experts,
    dequant_routed_mxfp4,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import dequant_mxfp6
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_Scheme,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark

logger = init_logger(__name__)


def activation_quant_dtype(
    ocp_mx_scheme: OCP_MX_Scheme | str,
) -> torch.dtype | str | None:
    """Activation dtype `moe_kernel_quantize_input` should fake-quantize to.

    Args:
        ocp_mx_scheme: The OCP MX scheme the emulated experts run. Accepts the
            enum member or its string value.

    Returns:
        A `quant_dtype` `moe_kernel_quantize_input` dispatches on, or None for
        weight-only schemes, which leave activations untouched.

    Raises:
        NotImplementedError: If the scheme has no emulated activation dtype.

    """
    if ocp_mx_scheme in {
        OCP_MX_Scheme.w_mxfp4,
        OCP_MX_Scheme.w_mxfp6_e3m2,
        OCP_MX_Scheme.w_mxfp6_e2m3,
    }:
        return None
    elif ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp4:
        return "mxfp4"
    elif ocp_mx_scheme in {
        OCP_MX_Scheme.w_mxfp4_a_mxfp6_e3m2,
        OCP_MX_Scheme.w_mxfp6_e3m2_a_mxfp6_e3m2,
    }:
        return "mxfp6_e3m2"
    elif ocp_mx_scheme in {
        OCP_MX_Scheme.w_mxfp4_a_mxfp6_e2m3,
        OCP_MX_Scheme.w_mxfp6_e2m3_a_mxfp6_e2m3,
    }:
        return "mxfp6_e2m3"
    elif ocp_mx_scheme in {
        OCP_MX_Scheme.w_mxfp4_a_fp8,
        OCP_MX_Scheme.w_mxfp6_e3m2_a_fp8,
        OCP_MX_Scheme.w_mxfp6_e2m3_a_fp8,
    }:
        return current_platform.fp8_dtype()
    raise NotImplementedError(
        f"No emulated activation dtype for OCP MX scheme {ocp_mx_scheme}."
        " Please open an issue."
    )


# Past this many top-k ids per local expert, dequantize every expert.
_ROUTED_MAX_IDS_PER_EXPERT = 4


class OCP_MXQuantizationEmulationTritonExperts(TritonExperts):
    """Extension of TritonExperts to support emulated OCP MX MoE experts.

    It may be used for OCP MX (MXFP4/MXFP6) models when the device does not
    have native support for these dtypes.
    """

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
        # Emulation dequantizes the checkpoint layout.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        logger.warning_once(
            "Using OCP_MXQuantizationEmulationTritonExperts MOE backend. This"
            " will dequantize weights on the fly and may be slower than native"
            " quantized MOE. Consider using a device with native OCP MX"
            " quantization support for better performance."
        )

        self.ocp_mx_scheme = quant_config.ocp_mx_scheme
        assert self.ocp_mx_scheme is not None, (
            "ocp_mx_scheme must be set in quant_config for"
            " OCP_MXQuantizationEmulationTritonExperts"
        )

        # `TritonExperts.apply` expects pre-dequantized weights,
        # which we handle in `apply` below.
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale

        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None

        self.quantization_emulation = True

        self._quant_dtype = activation_quant_dtype(self.ocp_mx_scheme)

        # Biases of the experts `apply` dequantized when it ran on a subset,
        # indexed like the dequantized weights; None means all experts.
        self._routed_w1_bias: torch.Tensor | None = None
        self._routed_w2_bias: torch.Tensor | None = None

    @property
    def w1_bias(self) -> torch.Tensor | None:
        if self._routed_w1_bias is not None:
            return self._routed_w1_bias
        return super().w1_bias

    @property
    def w2_bias(self) -> torch.Tensor | None:
        if self._routed_w2_bias is not None:
            return self._routed_w2_bias
        return super().w2_bias

    @staticmethod
    def is_supported_config(
        cls: type["mk.FusedMoEExperts"],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if not has_quark():
            return False, "kernel requires amd-quark package"

        return TritonExperts.is_supported_config(
            cls=cls,
            moe_config=moe_config,
            weight_key=weight_key,
            activation_key=activation_key,
            activation_format=activation_format,
        )

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self._quant_dtype

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key,
        activation_key,
    ) -> bool:
        # This class is used for emulation only - the oracle selects it
        # directly rather than via quant scheme matching.
        return True

    def _dequantize_weights(
        self,
        w: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize weights based on the OCP MX scheme."""
        if self.ocp_mx_scheme.startswith("w_mxfp4"):  # type: ignore[union-attr]
            return dequant_mxfp4(w, w_scale, dtype)
        elif self.ocp_mx_scheme.startswith("w_mxfp6_e3m2"):  # type: ignore[union-attr]
            return dequant_mxfp6(w, w_scale, quant_dtype="fp6_e3m2", float_dtype=dtype)
        elif self.ocp_mx_scheme.startswith("w_mxfp6_e2m3"):  # type: ignore[union-attr]
            return dequant_mxfp6(w, w_scale, quant_dtype="fp6_e2m3", float_dtype=dtype)
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={self.ocp_mx_scheme}")

    def _dequantize_routed(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor | None,
        w2_scale: torch.Tensor | None,
        topk_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """w1 and w2 of only the routed experts, topk_ids renumbered onto
        them and the expert of each slot (-1 for an unused one), or None to
        dequantize every expert.

        Every decision and shape depends only on topk_ids' shape, so this
        needs no host sync and also runs under graph capture.
        """
        num_experts = w1.size(0)
        if topk_ids.numel() == 0 or w1_scale is None or w2_scale is None:
            return None
        # A batch this large routes to nearly every expert: gathering would
        # only add launches.
        if topk_ids.numel() > _ROUTED_MAX_IDS_PER_EXPERT * num_experts:
            return None
        if (
            current_platform.is_rocm()
            and dtype == torch.bfloat16
            and self.ocp_mx_scheme.startswith("w_mxfp4")  # type: ignore[union-attr]
            # Rows of -1 ids stay unwritten. MX activation scales are per block,
            # but a dynamic fp8 a2 scale would be reduced over those rows too.
            and not (
                isinstance(self.quant_dtype, torch.dtype)
                and self.quant_config.a2_scale is None
            )
            and can_dequant_routed_mxfp4(w1, w1_scale)
            and can_dequant_routed_mxfp4(w2, w2_scale)
        ):
            # One slot per distinct expert; unused slots cost almost nothing.
            used, local_ids = dedup_routed_experts(topk_ids, num_experts)
            return (
                dequant_routed_mxfp4(w1, w1_scale, used),
                dequant_routed_mxfp4(w2, w2_scale, used),
                local_ids,
                used,
            )
        # Otherwise gather one expert per top-k slot. Past a quarter of the
        # experts that saves little (break-even near 0.4x on MI250X, 0.65x on
        # MI355X).
        if topk_ids.numel() > num_experts // 4:
            return None
        flat = topk_ids.reshape(-1)
        order = flat.argsort()
        used = flat[order]
        return (
            self._dequantize_weights(w1[used], w1_scale[used], dtype),
            self._dequantize_weights(w2[used], w2_scale[used], dtype),
            order.argsort().view_as(topk_ids).to(topk_ids.dtype),
            used,
        )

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
        """Apply emulated quantized MoE computation.

        This dequantizes the weights on the fly and calls TritonExperts.apply
        with activation quantization support.
        """
        assert w1.dtype == torch.uint8
        assert w2.dtype == torch.uint8

        w1_scale, w2_scale = self.w1_scale_val, self.w2_scale_val
        # Dequantizing every local expert writes the whole layer in bf16/fp16
        # on each call. Dequantize only the batch's experts where possible.
        routed = None
        if expert_map is None and self._lora_context is None:
            routed = self._dequantize_routed(
                w1, w2, w1_scale, w2_scale, topk_ids, hidden_states.dtype
            )
        w1_bias = w2_bias = None
        if routed is not None:
            w1_dequant, w2_dequant, topk_ids, used = routed
            global_num_experts = w1_dequant.size(0)
            # Unused slots (-1) are never referenced by the renumbered ids.
            slots = used.clamp(min=0)
            if self.quant_config.w1_bias is not None:
                w1_bias = self.quant_config.w1_bias[slots]
            if self.quant_config.w2_bias is not None:
                w2_bias = self.quant_config.w2_bias[slots]
        else:
            w1_dequant = self._dequantize_weights(w1, w1_scale, hidden_states.dtype)
            w2_dequant = self._dequantize_weights(w2, w2_scale, hidden_states.dtype)

        # Activation quantization/dequantization is deferred to
        # `moe_kernel_quantize_input` in TritonExperts.apply.
        self._routed_w1_bias, self._routed_w2_bias = w1_bias, w2_bias
        try:
            super().apply(
                output=output,
                hidden_states=hidden_states,
                w1=w1_dequant,
                w2=w2_dequant,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                a1q_scale=None,
                a2_scale=a2_scale,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
        finally:
            self._routed_w1_bias = self._routed_w2_bias = None
