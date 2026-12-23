# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.metadata import version

import torch
from packaging.version import Version

from vllm.model_executor.layers.quantization.utils.humming import (
    convert_linear_layer_to_humming_standard,
    prepare_humming_linear,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

from .base import (
    Fp8LinearKernel,
    Fp8LinearLayerConfig,
)


def _channel_scales_can_overflow_fp16() -> bool:
    """Whether Humming narrows to FP16 before it applies channel weight scales.

    vllm-project/humming#205 fixed the order after 0.1.21.post1, except in the
    UMMA kernels that Humming uses on SM10x and SM11x.
    """
    if Version(version("humming-kernels")) <= Version("0.1.21.post1"):
        return True
    capability = current_platform.get_device_capability()
    return capability is not None and capability.major in (10, 11)


class HummingFp8LinearKernel(Fp8LinearKernel):
    """Humming GEMM Kernel for FP8."""

    backend = "humming"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming only supported on CUDA"

        if not has_humming():
            return False, "Humming is not installed"

        if not current_platform.has_device_capability(75):
            return False, "Humming only supported on SM75+"

        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        # Layers may expand per-tensor scales to channels after this check.
        scale_shape = config.weight_quant_key.scale.group_shape
        has_channel_scale = scale_shape.is_per_channel() or scale_shape.is_per_tensor()
        if (
            config.out_dtype == torch.float16
            and has_channel_scale
            and _channel_scales_can_overflow_fp16()
        ):
            return False, "per-channel FP8 scales can overflow with FP16 outputs"

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.utils.humming import dtypes

        name_map = {"weight": "weight", "weight_scale": "weight_scale"}
        scale_torch_dtype = self.config.weight_quant_key.scale.dtype
        scale_dtype = dtypes.DataType.from_torch_dtype(scale_torch_dtype)

        quant_config = {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": scale_dtype,
        }

        assert self.config.weight_quant_key.scale2 is None
        scale_group_shape = self.config.weight_quant_key.scale.group_shape
        if scale_group_shape.is_per_tensor():
            quant_config["weight_scale_type"] = "tensor"
        elif scale_group_shape.is_per_channel():
            quant_config["weight_scale_type"] = "channel"
        elif scale_group_shape.is_per_group():
            quant_config["weight_scale_type"] = "group"
            quant_config["group_size"] = scale_group_shape.col
        else:
            assert scale_group_shape.row > 0 and scale_group_shape.col > 0
            quant_config["weight_scale_type"] = "block"
            quant_config["weight_scale_group_size_n"] = scale_group_shape.row
            quant_config["weight_scale_group_size"] = scale_group_shape.col

            if hasattr(layer, "weight_scale_inv"):
                name_map["weight_scale"] = "weight_scale_inv"

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        self.humming = prepare_humming_linear(layer, quant_config)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.humming(x, skip_bias_add=bias is None)

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        raise NotImplementedError("HummingFp8LinearKernel uses apply_weights directly")
