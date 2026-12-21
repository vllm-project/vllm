# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Humming linear preparation and execution."""

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import vllm.utils.humming as _hm
from vllm.model_executor.kernels.linear.base import LinearKernel
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

if TYPE_CHECKING:
    from vllm.utils.humming import (
        BaseInputSchema,
        BaseWeightSchema,
        HummingInputSchema,
        HummingWeightSchema,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeHummingLinearConfig:
    weight_schema: "BaseWeightSchema"
    input_schema: "BaseInputSchema"
    force_weight_schema: "HummingWeightSchema | None"
    force_input_schema: "HummingInputSchema | None"
    allow_input_schema_fallback: bool

    @property
    def requested_input_schema(self) -> "BaseInputSchema":
        return self.force_input_schema or self.input_schema


class NativeHummingLinearKernel(LinearKernel[NativeHummingLinearConfig]):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming only supported on CUDA"
        if not has_humming():
            return False, "Humming is not installed"
        if compute_capability is None:
            capability = current_platform.get_device_capability()
            if capability is not None:
                compute_capability = capability.to_int()
        if compute_capability is None:
            return False, "CUDA device capability is unavailable"
        if compute_capability < 75:
            return False, "Humming only supported on SM75+"
        return True, None

    @classmethod
    def can_implement(
        cls, config: NativeHummingLinearConfig
    ) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.quantization.utils.humming.linear import (
            HummingLinearForward,
            kernel_parameters,
            replace_layer_parameters,
        )
        from vllm.model_executor.layers.quantization.utils.humming.schema import (
            check_and_fallback_input_schema,
        )

        weight_schema, input_schema, force_weight_schema = deepcopy(
            (
                self.config.weight_schema,
                self.config.requested_input_schema,
                self.config.force_weight_schema,
            )
        )

        # convert from checkpoint format to humming format
        is_humming_weight = isinstance(weight_schema, _hm.HummingWeightSchema)
        is_humming_input = isinstance(input_schema, _hm.HummingInputSchema)

        if not is_humming_weight or not is_humming_input:
            weight_schema, tensors = weight_schema.convert_humming(
                tensors=layer.state_dict(),
                shape_n_stacks=layer.output_partition_sizes,
                shape_k_stacks=[layer.input_size_per_partition],
                param_dtype=layer.param_dtype,
            )

            input_schema, input_tensors = input_schema.convert_humming(
                tensors=layer.state_dict(),
                shape_n_stacks=layer.output_partition_sizes,
                shape_k_stacks=[layer.input_size_per_partition],
                param_dtype=layer.param_dtype,
            )
            tensors.update(input_tensors)
            replace_layer_parameters(layer, tensors, list(layer._parameters))
            del tensors

        # force requant (origin quant setting -> fp16/bf16 -> new_quant setting)
        assert isinstance(weight_schema, _hm.HummingWeightSchema)
        if force_weight_schema is not None and weight_schema != force_weight_schema:
            source_tensors = kernel_parameters(layer)
            tensors = weight_schema.requant_tensors(
                tensors=source_tensors,
                target_weight_schema=force_weight_schema,
                param_dtype=layer.param_dtype,
            )
            name = input_schema.static_tensor_scale_name
            if name is not None:
                tensors[name] = source_tensors[name]

            weight_schema = force_weight_schema

            names = [name for name in layer._parameters if name != "bias"]
            replace_layer_parameters(layer, tensors, names)
            del tensors

        input_schema = check_and_fallback_input_schema(
            weight_schema=weight_schema,
            input_schema=input_schema,
            param_dtype=layer.param_dtype,
            allow_fallback=self.config.allow_input_schema_fallback,
        )
        source_tensors = kernel_parameters(layer)
        layer_config, tensors = _hm.prepare_and_transform_humming_tensors(
            tensors=source_tensors,
            shape_n=layer.output_partition_sizes_sum,
            shape_k=layer.input_size_per_partition,
            weight_schema=weight_schema,
            input_schema=input_schema,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=layer.has_bias,
            torch_dtype=layer.param_dtype,
            device=layer.weight.device,
        )
        name = input_schema.static_tensor_scale_name
        if name is not None:
            tensors[name] = source_tensors[name]
        if "bias" in tensors:
            zero_bias = torch.zeros_like(tensors["bias"])
            layer.register_buffer("zero_bias", zero_bias)
        replace_layer_parameters(layer, tensors, list(layer._parameters))

        self.humming = HummingLinearForward.from_layer(
            layer, layer_config, weight_schema.hadamard_block_size
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.humming(x, skip_bias_add=bias is None)
