# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from fractions import Fraction

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    get_fp8_min_max,
    kFp8StaticTensorSym,
    kMxfp4Static,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from .quark_scheme import QuarkScheme

logger = init_logger(__name__)


__all__ = ["QuarkW4A8_MXFP4_FP8"]

OCP_MX_BLOCK_SIZE = 32


class QuarkW4A8_MXFP4_FP8(QuarkScheme):
    """- Weights: MXFP4 with E8M0 scales per block of 32
    - Activations: FP8 E4M3 (static per-tensor quantization)

    By default, uses the AITER Triton kernel on supported MX hardware or
    FlyDSL on RDNA4. Falls back to emulation if the corresponding kernel
    is unavailable.
    """

    supported_activation_quant_keys = [kFp8StaticTensorSym]
    supported_weight_quant_keys = [kMxfp4Static]

    def __init__(
        self,
        activation_quant_key: QuantKey | None,
    ):
        super().__init__(kMxfp4Static, activation_quant_key)
        self.out_dtype = None

        self.weight_dtype = "mxfp4"
        self.packed_factor: Fraction = Fraction(2, 1)  # 2 FP4 values per byte
        self.weight_block_size = OCP_MX_BLOCK_SIZE

        self.fp8_min, self.fp8_max = get_fp8_min_max()
        self.fp8_dtype = current_platform.fp8_dtype()

        self.kernel = None
        self.use_aiter_kernel = False
        kernel_supported_gpu = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_rdna4

            if on_rdna4():
                from vllm.model_executor.kernels.linear import (
                    Rdna4Mxfp4LinearKernel,
                    _get_linear_backend,
                    _resolve_linear_activation_key,
                    init_mxfp4_linear_kernel,
                )

                backend = _get_linear_backend(quantization="mxfp4")
                kernel_name = Rdna4Mxfp4LinearKernel.__name__
                # Quark's local emulation always quantizes inputs as static FP8.
                # Dispatch other activation requests even without FlyDSL.
                activation_quant_key = _resolve_linear_activation_key(
                    activation_quant_key
                )
                if (
                    activation_quant_key != kFp8StaticTensorSym
                    or backend == "flydsl"
                    or (
                        backend == "auto"
                        and kernel_name not in envs.VLLM_DISABLED_KERNELS
                        and Rdna4Mxfp4LinearKernel.is_supported()[0]
                    )
                ):
                    self.kernel = init_mxfp4_linear_kernel(
                        activation_quant_key, has_static_input_scale=True
                    )
                    return

            kernel_supported_gpu = current_platform.supports_mx()

        self.use_aiter_kernel = is_aiter_found_and_supported() and kernel_supported_gpu

        if not self.use_aiter_kernel:
            logger.warning_once(
                "[W4A8 MXFP4+FP8] Aiter Triton kernel not found. Using emulation mode."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def get_packed_dim(self, dim: int) -> int:
        assert dim % 2 == 0, f"Dimension {dim} must be even for MXFP4 packing"
        return dim // 2

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        # MXFP4 WEIGHT (packed, 2 values per byte)
        weight = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                self.get_packed_dim(input_size_per_partition),
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=self.packed_factor,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # WEIGHT SCALE (E8M0 format, per block of 32)
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.weight_block_size,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE (FP8 per-tensor static scale)
        input_scale = PerTensorScaleParameter(
            data=torch.empty(
                len(output_partition_sizes),
                dtype=torch.float32,
            ),
            weight_loader=weight_loader,
        )
        # Initialize to avoid NaN
        input_scale[:] = torch.finfo(torch.float32).min
        layer.register_parameter("input_scale", input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        input_scale = layer.input_scale.data
        # For fused modules (QKV), take the max scale
        if input_scale.numel() != 1:
            input_scale = input_scale.max()
        if current_platform.is_fp8_fnuz():
            # Checkpoint scales map to 448, but vLLM clamps e4m3fnuz to 224.
            input_scale = input_scale * 2

        replace_parameter(
            layer, "input_scale", torch.tensor(input_scale, dtype=torch.float32)
        )
        if self.kernel is not None:
            self.kernel.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.kernel is not None:
            return self.kernel.apply_weights(layer, x, bias)
        if self.use_aiter_kernel:
            return self._apply_aiter_kernel(layer, x, bias)
        else:
            return self._apply_emulation(layer, x, bias)

    def _apply_aiter_kernel(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x.shape[0]
        out_dtype = x.dtype if self.out_dtype is None else self.out_dtype

        input_scale = layer.input_scale
        x_fp8 = (x / input_scale).clamp(self.fp8_min, self.fp8_max).to(self.fp8_dtype)

        # Broadcast per-tensor scale to per-row (M, 1) for Aiter kernel
        x_scales = input_scale.expand(M, 1).to(dtype=torch.float32, device=x.device)

        y = rocm_aiter_ops.gemm_a8wfp4(
            x_fp8, layer.weight, x_scales, layer.weight_scale, out_dtype
        )

        if bias is not None:
            y = y + bias

        return y

    def _apply_emulation(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            dequant_mxfp4,
        )

        weight_dq = dequant_mxfp4(
            layer.weight,
            layer.weight_scale,
            x.dtype,
        )

        input_scale = layer.input_scale
        x_fp8 = (x / input_scale).clamp(self.fp8_min, self.fp8_max).to(self.fp8_dtype)
        x_dq = (x_fp8.to(x.dtype) * input_scale).to(x.dtype)

        return F.linear(x_dq, weight_dq, bias)
