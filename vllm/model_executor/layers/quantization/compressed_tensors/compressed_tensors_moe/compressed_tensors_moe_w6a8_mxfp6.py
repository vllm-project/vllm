# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.config.quantization import user_activation_override
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoeWeightScaleSupported,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    convert_to_humming_moe_kernel_format,
    get_humming_moe_quant_config,
    humming_moe_input_schema,
    make_humming_moe_kernel,
    select_humming_moe_experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    MXFP_SCALE_DTYPE,
    QuantKey,
    kMxfp6E2M3Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import (
    move_parameter,
    replace_parameter,
    set_weight_attrs,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

MXFP6_GROUP_SIZE = 32

# Packed MXFP6 E2M3 (four codes LSB-first in three bytes, E8M0 group-32 scales)
# is already Humming's float6e2m3 layout once viewed as int32.
_HUMMING_MXFP6_CONFIG = {
    "quant_method": "humming",
    "dtype": "float6e2m3",
    "scale_dtype": "float8e8m0",
    "group_size": MXFP6_GROUP_SIZE,
    "weight_scale_type": "group",
}


class CompressedTensorsW6A8Mxfp6MoEMethod(CompressedTensorsMoEMethod):
    """Compressed-tensors MoE method for mxfp6-pack-quantized experts.

    MXFP6 (E2M3) weights with E8M0 group-32 scales. Activations are dynamically
    quantized to MXFP8, or kept in 16-bit for weight-only checkpoints. Runs on
    Humming's MoE kernels.
    """

    # Processed weights no longer match the registered checkpoint names.
    supports_pre_processed_weights = False

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None):
        super().__init__(moe)
        if moe.has_bias:
            raise ValueError("MXFP6 MoE does not support expert biases.")
        if moe.moe_backend not in ("auto", "humming"):
            raise ValueError(
                f"MXFP6 MoE runs only on Humming, got moe_backend={moe.moe_backend!r}."
            )
        override, override_is_set = user_activation_override(
            "moe", get_current_vllm_config_or_none()
        )
        if override_is_set:
            activation_key = override
        if activation_key not in (None, kMxfp8Dynamic):
            raise ValueError(
                f"MXFP6 MoE supports 16-bit or MXFP8 activations, got {activation_key}."
            )
        # Humming's MXFP8 activations (E8M0 scales) need SM100+.
        if activation_key is not None and not current_platform.has_device_capability(
            100
        ):
            if override_is_set or envs.VLLM_STRICT_QUANT_SCHEME:
                raise ValueError("MXFP6 MoE with MXFP8 activations requires SM100+.")
            logger.warning_once(
                "MXFP6 MoE runs MXFP8 activations as 16-bit below SM100. Set "
                "VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback."
            )
            activation_key = None
        self.activation_key = activation_key
        self.experts_cls = select_humming_moe_experts(
            config=moe,
            weight_key=kMxfp6E2M3Static,
            activation_key=activation_key,
        )
        if self.experts_cls is None:
            raise ValueError(
                "MXFP6 MoE requires Humming (CUDA SM75+ with humming installed)."
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if (
            hidden_size % MXFP6_GROUP_SIZE
            or intermediate_size_per_partition % MXFP6_GROUP_SIZE
        ):
            raise ValueError(
                "MXFP6 MoE needs hidden and per-partition intermediate sizes that "
                f"are multiples of {MXFP6_GROUP_SIZE}, got {hidden_size} and "
                f"{intermediate_size_per_partition}"
            )
        layer.num_experts = num_experts
        layer.params_dtype = params_dtype
        w13_n = self.moe.w13_num_shards * intermediate_size_per_partition
        shapes = {
            "w13": (w13_n, hidden_size),
            "w2": (hidden_size, intermediate_size_per_partition),
        }
        for prefix, (n, k) in shapes.items():
            weight = torch.nn.Parameter(
                torch.zeros(num_experts, n, k * 3 // 4, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.register_parameter(f"{prefix}_weight_packed", weight)
            set_weight_attrs(weight, extra_weight_attrs)

            scale = torch.nn.Parameter(
                torch.zeros(
                    num_experts, n, k // MXFP6_GROUP_SIZE, dtype=MXFP_SCALE_DTYPE
                ),
                requires_grad=False,
            )
            layer.register_parameter(f"{prefix}_weight_scale", scale)
            set_weight_attrs(
                scale,
                {
                    **extra_weight_attrs,
                    "quant_method": FusedMoeWeightScaleSupported.GROUP.value,
                },
            )

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        for prefix in ("w13", "w2"):
            move_parameter(layer, f"{prefix}_weight_packed", f"{prefix}_weight")
            weight = getattr(layer, f"{prefix}_weight").data
            replace_parameter(
                layer,
                f"{prefix}_weight",
                weight.view(weight.shape[0], weight.shape[1], -1).view(torch.int32),
            )
            scale = getattr(layer, f"{prefix}_weight_scale").data
            replace_parameter(
                layer, f"{prefix}_weight_scale", scale.view(torch.float8_e8m0fnu)
            )

        convert_to_humming_moe_kernel_format(
            layer,
            quant_config=_HUMMING_MXFP6_CONFIG,
            input_schema=humming_moe_input_schema(self.activation_key),
            allow_input_schema_fallback=False,
        )

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_humming_moe_kernel(
            self.moe_quant_config,
            self.moe,
            self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return get_humming_moe_quant_config(
            layer,
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
