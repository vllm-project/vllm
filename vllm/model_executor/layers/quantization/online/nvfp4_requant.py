# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 routed experts re-quantized to MXFP4 at load (ROCm).

GLM-5.4 NVFP4 checkpoints keep the dense/base linears in MXFP8 but store
routed experts as compressed-tensors NVFP4 (E2M1 values, group-16 E4M3 block
scales, per-expert FP32 global scales).  ROCm has no NVFP4 MoE kernel for this
layout, so we keep the checkpoint bytes only long enough to load one layer at
a time, dequantize each expert to bf16, and quantize it to MXFP4 (E2M1 values,
power-of-two E8M0 scales per 32 elements) for the AITER MXFP4 MoE kernels.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoeWeightScaleSupported,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    TRITON_BACKENDS,
    Mxfp4MoeBackend,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    MXFP4_BLOCK_SIZE,
    Mxfp4OnlineMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    mxfp4_quantize,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_nvfp4_moe_weights,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_online_processing,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

logger = init_logger(__name__)


_NVFP4_REQUANT_ACTS = ("a8w4", "a4w4", "a16w4")


def _nvfp4_requant_act() -> str:
    act = os.environ.get("VLLM_NVFP4_MOE_REQUANT_ACT", "a8w4").lower()
    if act not in _NVFP4_REQUANT_ACTS:
        raise ValueError(
            f"VLLM_NVFP4_MOE_REQUANT_ACT={act!r} is not supported; "
            f"expected one of {_NVFP4_REQUANT_ACTS}."
        )
    return act


def _quantize_mxfp4_moe_weight(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize all stacked experts in one call.

    `mxfp4_quantize` reshapes to 2D and quantizes the last dimension, so
    batching over the expert dim gives the same scales and codes as the
    per-expert loop in `online/mxfp4.py` with far fewer kernel launches.
    """
    q, s = mxfp4_quantize(weight.contiguous())
    return q.contiguous(), s.contiguous()


class NVFP4ExpertsAsMxfp4FusedMoE(Mxfp4OnlineMoEMethod):
    """NVFP4 routed experts loaded from a checkpoint and stored as MXFP4.

    The compressed-tensors NVFP4 parameters are created on the meta device so
    the layerwise online processor materializes one layer at a time, loads its
    checkpoint tensors, dequantizes each expert to bf16 and immediately
    quantizes it to MXFP4.  Only the MXFP4 weights stay resident.
    """

    uses_meta_device = True

    def __init__(self, quant_config, layer: RoutedExperts) -> None:
        self.group_size = 16
        self.quant_config = quant_config
        act = _nvfp4_requant_act()
        moe_config = layer.moe_config
        if act == "a16w4" and moe_config.moe_backend == "auto":
            moe_config.moe_backend = "aiter_triton_mxfp4_bf16"
        activation_key = kMxfp4Dynamic if act == "a4w4" else None
        super().__init__(moe=moe_config, activation_quant_key=activation_key)
        self.w13_precision_config = None
        self.w2_precision_config = None
        logger.info_once(
            "NVFP4 routed experts re-quantized to MXFP4 at load (%s, %s)",
            act,
            self.mxfp4_backend.value,
        )

    def get_fused_moe_quant_config(self, layer):
        if self.mxfp4_backend in TRITON_BACKENDS or self.mxfp4_backend in (
            Mxfp4MoeBackend.AITER_MXFP4_FP8,
        ):
            return make_mxfp4_moe_quant_config(
                mxfp4_backend=self.mxfp4_backend,
                w1_scale=self.w13_precision_config,
                w2_scale=self.w2_precision_config,
                w1_bias=getattr(layer, "w13_bias", None),
                w2_bias=getattr(layer, "w2_bias", None),
                a1_scale=layer.w13_input_scale,
                a2_scale=layer.w2_input_scale,
                swiglu_limit=getattr(layer, "swiglu_limit", None),
                gemm1_alpha=getattr(layer, "swiglu_alpha", None),
                gemm1_beta=getattr(layer, "swiglu_beta", None),
                layer=layer,
            )
        return super().get_fused_moe_quant_config(layer)

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.num_experts = num_experts
        layer.params_dtype = params_dtype
        layer.orig_dtype = params_dtype
        w13_num_shards = 2 if self.moe.is_act_and_mul else 1

        def meta_param(shape, dtype, attrs):
            p = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False
            )
            set_weight_attrs(p, attrs)
            return p

        base_attrs = dict(extra_weight_attrs)
        group_attrs = dict(base_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value
        tensor_attrs = dict(base_attrs)
        tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

        layer.register_parameter(
            "w13_weight_packed",
            meta_param(
                (num_experts, w13_num_shards * intermediate_size_per_partition,
                 hidden_size // 2),
                torch.uint8,
                base_attrs,
            ),
        )
        layer.register_parameter(
            "w2_weight_packed",
            meta_param(
                (num_experts, hidden_size, intermediate_size_per_partition // 2),
                torch.uint8,
                base_attrs,
            ),
        )
        layer.register_parameter(
            "w13_weight_scale",
            meta_param(
                (num_experts, w13_num_shards * intermediate_size_per_partition,
                 hidden_size // self.group_size),
                torch.float8_e4m3fn,
                group_attrs,
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            meta_param(
                (num_experts, hidden_size,
                 intermediate_size_per_partition // self.group_size),
                torch.float8_e4m3fn,
                group_attrs,
            ),
        )
        layer.register_parameter(
            "w13_weight_global_scale",
            meta_param((num_experts, w13_num_shards), torch.float32, tensor_attrs),
        )
        layer.register_parameter(
            "w2_weight_global_scale",
            meta_param((num_experts,), torch.float32, tensor_attrs),
        )
        layer.register_parameter(
            "w13_input_global_scale",
            meta_param((num_experts, w13_num_shards), torch.float32, tensor_attrs),
        )
        layer.register_parameter(
            "w2_input_global_scale",
            meta_param((num_experts,), torch.float32, tensor_attrs),
        )
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        layer.weight_block_size = [1, MXFP4_BLOCK_SIZE]
        initialize_online_processing(layer)

    def _requant(self, layer: RoutedExperts):
        num_experts = layer.local_num_experts
        dtype = layer.orig_dtype
        w13 = w2 = w13_scale = w2_scale = None
        for experts, w13_bf16, w2_bf16 in dequantize_nvfp4_moe_weights(
            layer.w13_weight_packed.data,
            layer.w13_weight_scale.data,
            layer.w13_weight_global_scale.data,
            layer.w2_weight_packed.data,
            layer.w2_weight_scale.data,
            layer.w2_weight_global_scale.data,
            dtype,
            group_size=self.group_size,
            invert_global_scales=True,
        ):
            q13, s13 = _quantize_mxfp4_moe_weight(w13_bf16)
            q2, s2 = _quantize_mxfp4_moe_weight(w2_bf16)
            if w13 is None:
                w13 = torch.empty(
                    (num_experts, *q13.shape[1:]), dtype=q13.dtype,
                    device=q13.device,
                )
                w13_scale = torch.empty(
                    (num_experts, *s13.shape[1:]), dtype=s13.dtype,
                    device=s13.device,
                )
                w2 = torch.empty(
                    (num_experts, *q2.shape[1:]), dtype=q2.dtype,
                    device=q2.device,
                )
                w2_scale = torch.empty(
                    (num_experts, *s2.shape[1:]), dtype=s2.dtype,
                    device=s2.device,
                )
            w13[experts] = q13
            w13_scale[experts] = s13
            w2[experts] = q2
            w2_scale[experts] = s2
        assert w13 is not None and w2 is not None
        return w13, w13_scale, w2, w2_scale

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:
            raise ValueError(
                "NVFP4 -> MXFP4 requant needs an MXFP4 MoE backend, and none "
                "is available on this platform."
            )
        w13, w13_scale, w2, w2_scale = self._requant(layer)
        for name in (
            "w13_weight_packed",
            "w13_weight_global_scale",
            "w13_input_global_scale",
            "w2_weight_packed",
            "w2_weight_global_scale",
            "w2_input_global_scale",
        ):
            if hasattr(layer, name):
                delattr(layer, name)
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)
        torch.accelerator.empty_cache()
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        self._setup_kernel(layer, w13, w2, w13_scale, w2_scale, None, None)
        layer._already_called_process_weights_after_loading = True
