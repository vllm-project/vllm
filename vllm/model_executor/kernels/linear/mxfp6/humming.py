# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.humming import (
    convert_linear_layer_to_humming_standard,
    humming_executed_input_quant_key,
    prepare_humming_linear,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp6E2M3Static,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

from .base import MxFp6LinearKernel, MxFp6LinearLayerConfig


class HummingMxFp6LinearKernel(MxFp6LinearKernel):
    """Humming GEMM for packed MXFP6 E2M3 and E3M2 weights."""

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
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        try:
            quant_key_to_input_schema(config.activation_quant_key)
        except ValueError as error:
            return False, str(error)
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # E2M3 and E3M2 weights accept the same activations.
        return humming_executed_input_quant_key(
            {
                "quant_method": "humming",
                "dtype": "float6e3m2",
                "scale_dtype": "float8e8m0",
                "group_size": 32,
                "weight_scale_type": "group",
            },
            activation_quant_key,
        )

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight_dtype = "float6e3m2"
        if self.config.weight_quant_key == kMxfp6E2M3Static:
            weight_dtype = "float6e2m3"

        quant_config = {
            "quant_method": "humming",
            "dtype": weight_dtype,
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        }
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)

        convert_linear_layer_to_humming_standard(
            layer=layer,
            name_map={"weight": "weight", "weight_scale": "weight_scale"},
        )
        input_schema = quant_key_to_input_schema(self.config.activation_quant_key)
        self.humming = prepare_humming_linear(
            layer, quant_config, input_schema=input_schema
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.humming(x, skip_bias_add=bias is None)
