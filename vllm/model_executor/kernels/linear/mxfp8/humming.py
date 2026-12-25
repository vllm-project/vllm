# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import replace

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
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig


class HummingMxfp8LinearKernel(Mxfp8LinearKernel):
    """Humming GEMM Kernel for MXFP8."""

    backend = "humming"

    weight_quant_config = {
        "quant_method": "humming",
        "dtype": "float8e4m3",
        "scale_dtype": "float8e8m0",
        "group_size": 32,
        "weight_scale_type": "group",
    }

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
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # Always converts for MXFP8 activations, whatever the layer requests.
        return humming_executed_input_quant_key(cls.weight_quant_config, kMxfp8Dynamic)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)
        name_map = {"weight": "weight", "weight_scale": "weight_scale"}

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = quant_key_to_input_schema(kMxfp8Dynamic)
        self.humming = prepare_humming_linear(
            layer, self.weight_quant_config, input_schema=input_schema
        )
        if (
            getattr(layer, "needs_consistent_prefill", False)
            and self.humming.quant_key is None
            and layer.bias is None
        ):
            from vllm.utils.humming import dtypes

            if self.humming.layer_config.a_dtype != dtypes.bfloat16:
                return
            # Share packed weights and workspace. Only the reduction policy differs.
            config = json.loads(self.humming.compute_config)
            config["use_batch_invariant"] = True
            layer.consistent_prefill_forward = replace(
                self.humming, compute_config=json.dumps(config)
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.humming(x, skip_bias_add=bias is None)
