# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import torch

from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
from vllm.model_executor.layers.fusion.quant_activation import (
    expose_input_quant_key,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import move_parameter, replace_parameter

logger = init_logger(__name__)


__all__ = ["CompressedTensorsW4A4Fp4"]


class CompressedTensorsW4A4Fp4(CompressedTensorsScheme):
    def __init__(self, use_a16: bool = False):
        self.use_a16 = use_a16
        self.kernel = init_nvfp4_linear_kernel(
            activation_quant_key=None if use_a16 else kNvfp4Dynamic
        )
        self.group_size = 16

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        if input_size_per_partition != input_size:
            # A TP split inside a scale group would pair codes with other
            # groups' scales.
            verify_group_size_divides_partition(
                input_size_per_partition,
                self.group_size,
                getattr(layer, "prefix", None),
            )
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        # Weight
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight)

        # Global Weight Scale
        weight_global_scale = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_global_scale", weight_global_scale)

        # Per Group Weight Scale
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // self.group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_scale", weight_scale)

        if not self.use_a16:
            input_global_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter("input_global_scale", input_global_scale)

        expose_input_quant_key(layer, self.kernel)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Rename CT checkpoint names to standardized names
        move_parameter(layer, "weight_packed", "weight")

        # Check for mismatched weight global scales
        if torch.unique(layer.weight_global_scale).numel() != 1:
            logger.warning_once(
                "In NVFP4 linear, the weight global scale is different"
                " for parallel layers (e.g. q_proj, k_proj, v_proj). This "
                " will likely result in reduced accuracy. Please verify the model"
                " accuracy. Consider using a checkpoint with a shared global NVFP4"
                " scale for fused layers."
            )

        # Process weight global scale (CT stores as divisors, i.e. 1/scale)
        weight_global_scale = layer.weight_global_scale.max().to(torch.float32)
        replace_parameter(layer, "weight_global_scale", 1.0 / weight_global_scale)

        if not self.use_a16:
            if torch.unique(layer.input_global_scale).numel() != 1:
                logger.warning_once(
                    "In NVFP4 linear, the input global scale is different"
                    " for parallel layers (e.g. q_proj, k_proj, v_proj). This "
                    " will likely result in reduced accuracy. Please verify the model"
                    " accuracy. Consider using a checkpoint with a shared global NVFP4"
                    " scale for fused layers."
                )
            # Process input global scale and pre-compute alpha for W4A4 mode
            input_global_scale_inv = layer.input_global_scale.max().to(torch.float32)
            replace_parameter(
                layer,
                "input_global_scale",
                (1.0 / input_global_scale_inv).to(torch.float32),
            )

            # Pre-compute alpha and inverse for runtime quantization
            replace_parameter(layer, "input_global_scale_inv", input_global_scale_inv)
            replace_parameter(
                layer, "alpha", layer.input_global_scale * layer.weight_global_scale
            )

        # Convert layer to NVFP4 linear kernel format
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.kernel.apply_weights(layer=layer, x=x, bias=bias)
