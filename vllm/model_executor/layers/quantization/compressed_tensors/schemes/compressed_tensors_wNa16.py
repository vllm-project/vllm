# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable
from fractions import Fraction

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from vllm import envs
from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.logger import init_logger
from vllm.model_executor.determinism.batch_invariant import matmul_batch_invariant
from vllm.model_executor.kernels.linear import (
    MPLinearKernel,
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_empty,
    marlin_repeat_scales_on_all_ranks,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.scalar_type import scalar_types

logger = init_logger(__name__)

__all__ = ["CompressedTensorsWNA16"]
WNA16_SUPPORTED_TYPES_MAP = {
    2: scalar_types.uint2b2,
    3: scalar_types.uint3b4,
    4: scalar_types.uint4b8,
    5: scalar_types.uint5b16,
    6: scalar_types.uint6b32,
    7: scalar_types.uint7b64,
    8: scalar_types.uint8b128,
}
WNA16_ZP_SUPPORTED_TYPES_MAP = {
    2: scalar_types.uint2,
    3: scalar_types.uint3,
    4: scalar_types.uint4,
    5: scalar_types.uint5,
    6: scalar_types.uint6,
    7: scalar_types.uint7,
    8: scalar_types.uint8,
}
WNA16_SUPPORTED_BITS = list(WNA16_SUPPORTED_TYPES_MAP.keys())


class CompressedTensorsWNA16(CompressedTensorsScheme):
    _kernel_backends_being_used: set[str] = set()

    def __init__(
        self,
        strategy: str,
        num_bits: int,
        group_size: int | None = None,
        symmetric: bool | None = True,
        layer_name: str | None = None,
    ):
        self.num_bits = num_bits
        self.pack_factor = Fraction(32, num_bits)
        self.strategy = strategy
        self.symmetric = symmetric
        self.group_size = -1 if group_size is None else group_size
        self.layer_name = layer_name
        # Marlin picks its tiling and K-split from the number of tokens, so its
        # results depend on the batch size. In batch-invariant mode keep the
        # checkpoint layout, unpack the weight and use the batch-invariant matmul.
        self.use_batch_invariant = envs.VLLM_BATCH_INVARIANT
        self.kernel: MPLinearKernel | None = None

        if self.group_size == -1 and self.strategy != "channel":
            raise ValueError(
                "Pack-quantized format requires group quantization "
                "or channelwise quantization, but found no group "
                "size and strategy is not channelwise."
            )

        if num_bits not in WNA16_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Unsupported num_bits = {num_bits}. "
                f"Supported num_bits = {list(WNA16_SUPPORTED_TYPES_MAP)}"
            )

        if not self.symmetric and num_bits not in WNA16_ZP_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Asymmetric quantization not supported for "
                f"num_bits = {num_bits}. Supported: "
                f"{list(WNA16_ZP_SUPPORTED_TYPES_MAP)}"
            )

        self.quant_type = (
            WNA16_ZP_SUPPORTED_TYPES_MAP[num_bits]
            if not self.symmetric
            else WNA16_SUPPORTED_TYPES_MAP[num_bits]
        )

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        return self.kernel is not None and (
            self.kernel.supports_pre_processed_weights
            or isinstance(self.kernel, MarlinLinearKernel)
            and self.kernel.config.act_type in (torch.float16, torch.bfloat16)
        )

    @classmethod
    def get_min_capability(cls) -> int:
        # Turing and up
        return 75

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_size: int,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.output_partition_sizes = output_partition_sizes
        layer.params_dtype = params_dtype

        mp_linear_kernel_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=self.quant_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=not self.symmetric,
        )

        chosen: type[MPLinearKernel] | None
        try:
            chosen = choose_mp_linear_kernel(mp_linear_kernel_config)
        except ValueError:
            if not self.use_batch_invariant:
                raise
            chosen = None
        use_fallback = self.use_batch_invariant and (
            chosen is None or not chosen.supports_batch_invariance()
        )
        kernel_type = None if use_fallback else chosen
        backend_name = (
            kernel_type.__name__
            if kernel_type is not None
            else "dequantize + batch-invariant matmul"
        )

        if backend_name not in self._kernel_backends_being_used:
            logger.debug("Using %s for CompressedTensorsWNA16", backend_name)
            self._kernel_backends_being_used.add(backend_name)

        # If group_size is -1, we are in channelwise case.
        group_size = self.group_size if self.group_size != -1 else input_size
        row_parallel = input_size != input_size_per_partition
        partition_scales = not marlin_repeat_scales_on_all_ranks(
            self.group_size, row_parallel
        )

        scales_and_zp_size = input_size // group_size

        if partition_scales:
            verify_group_size_divides_partition(
                input_size_per_partition, group_size, self.layer_name
            )
            scales_and_zp_size = input_size_per_partition // group_size

        packed_input_dim = math.ceil(input_size_per_partition * self.num_bits / 32)
        weight = PackedvLLMParameter(
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
            packed_factor=self.pack_factor,
            packed_dim=1,
            data=torch.empty(
                output_size_per_partition,
                packed_input_dim,
                dtype=torch.int32,
            ),
        )

        weight_scale_args = {
            "weight_loader": weight_loader,
            "data": torch.empty(
                output_size_per_partition,
                scales_and_zp_size,
                dtype=params_dtype,
            ),
        }

        packed_output_dim = math.ceil(output_size_per_partition * self.num_bits / 32)
        zeros_args = {
            "weight_loader": weight_loader,
            "data": torch.zeros(
                packed_output_dim,
                scales_and_zp_size,
                dtype=torch.int32,
            ),
        }

        if not partition_scales:
            weight_scale = ChannelQuantScaleParameter(output_dim=0, **weight_scale_args)

            if not self.symmetric:
                qzeros = PackedColumnParameter(
                    output_dim=0,
                    packed_dim=0,
                    packed_factor=self.pack_factor,
                    **zeros_args,
                )
        else:
            weight_scale = GroupQuantScaleParameter(
                output_dim=0, input_dim=1, **weight_scale_args
            )
            if not self.symmetric:
                qzeros = PackedvLLMParameter(
                    input_dim=1,
                    output_dim=0,
                    packed_dim=0,
                    packed_factor=self.pack_factor,
                    **zeros_args,
                )

        # A 2D array defining the original shape of the weights
        # before packing
        weight_shape = BasevLLMParameter(
            data=torch.empty(2, dtype=torch.int64), weight_loader=weight_loader
        )

        layer.register_parameter("weight_packed", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)

        if not self.symmetric:
            layer.register_parameter("weight_zero_point", qzeros)

        if kernel_type is not None:
            self.kernel = kernel_type(
                mp_linear_kernel_config,
                w_q_param_name="weight_packed",
                w_s_param_name="weight_scale",
                w_zp_param_name="weight_zero_point",
            )
            if self.symmetric and isinstance(self.kernel, MarlinLinearKernel):
                # Marlin consumes an empty zero-point parameter for symmetric
                # weights. Register it before processed tensors are attached.
                layer.register_parameter(
                    "w_zp", marlin_make_empty(layer.weight_packed.device)
                )

    # Checkpoints are serialized in compressed-tensors format, which is
    # different from the format the kernel may want. Handle repacking here.
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            if not self.supports_pre_processed_weights:
                raise RuntimeError(
                    "Pre-processed compressed-tensors WNA16 weights require "
                    "Humming, or Marlin with FP16 or BF16 activations"
                )
            assert self.kernel is not None
            if self.symmetric and isinstance(self.kernel, MarlinLinearKernel):
                self.kernel.w_zp_name = "w_zp"
            self.kernel.restore_pre_processed_weights(layer)
            return
        if self.kernel is None:
            # Keep the checkpoint layout: Marlin's reduction depends on M.
            for name in ("weight_packed", "weight_scale", "weight_zero_point"):
                if hasattr(layer, name):
                    replace_parameter(layer, name, getattr(layer, name).data)
            return
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        if self.kernel is None:
            shape = torch.Size(
                (layer.output_size_per_partition, layer.input_size_per_partition)
            )
            weight = unpack_from_int32(layer.weight_packed, self.num_bits, shape)
            weight = weight.to(layer.weight_scale.dtype).reshape(
                shape[0], layer.weight_scale.shape[1], -1
            )
            if not self.symmetric:
                zero_point = unpack_from_int32(
                    layer.weight_zero_point,
                    self.num_bits,
                    layer.weight_scale.shape,
                    packed_dim=0,
                )
                weight = weight - zero_point.unsqueeze(-1)
            weight = (weight * layer.weight_scale.unsqueeze(-1)).reshape(shape)
            output = matmul_batch_invariant(x, weight.t().to(x.dtype))
            if bias is not None:
                output.add_(bias)
            return output
        return self.kernel.apply_weights(layer, x, bias)
