# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import ClassVar

import torch

from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    NVFP4_PER_TOKEN_BASE_GLOBAL_SCALE,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    pad_nvfp4_weight_for_cutlass,
    slice_nvfp4_output,
    swizzle_blockscale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_prepare_bf16_fp4_weights,
    flashinfer_scaled_fp4_mm,
    has_flashinfer,
    has_flashinfer_b12x_gemm,
    has_flashinfer_bf16_fp4,
)

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig


class FlashInferCuteDslNvFp4W4A16LinearKernel(NvFp4LinearKernel):
    """BF16 x NVFP4 GEMM via FlashInfer's CuTe-DSL backend."""

    backend = "flashinfer_cutedsl"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if compute_capability is None:
            if not current_platform.is_cuda():
                return False, "FlashInfer CuTe-DSL W4A16 requires CUDA"
            capability = current_platform.get_device_capability()
            if capability is None:
                return False, "CUDA compute capability is unavailable"
            compute_capability = capability.to_int()

        if compute_capability not in (100, 103) and not (
            compute_capability >= 120 and compute_capability < 130
        ):
            return False, "FlashInfer CuTe-DSL W4A16 requires sm_100 or sm_12x"
        if not has_flashinfer_bf16_fp4():
            return False, "FlashInfer CuTe-DSL BF16 x FP4 GEMM is unavailable"
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        act_dtype = config.act_dtype if config is not None else None
        if act_dtype not in (None, torch.bfloat16):
            return False, f"requires BF16 activations, got {act_dtype}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        padded_weight, weights_padding_bytes = pad_nvfp4_weight_for_cutlass(
            layer.weight.data, alignment=64
        )
        swizzled_scale = swizzle_blockscale(layer.weight_scale.data)
        weight, weight_scale, global_scale = flashinfer_prepare_bf16_fp4_weights(
            padded_weight,
            swizzled_scale,
            layer.weight_global_scale.data.reshape(1),
            backend="cute-dsl",
        )
        assert global_scale is not None

        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", weight_scale)
        replace_parameter(layer, "weight_global_scale", global_scale)
        layer.weights_padding_cols = weights_padding_bytes

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(
                f"FlashInfer CuTe-DSL W4A16 requires BF16 input, got {x.dtype}"
            )

        output_size = layer.output_size_per_partition
        output_shape = [*x.shape[:-1], output_size]
        x_2d = x.reshape(-1, x.shape[-1])
        weights_padding_bytes = getattr(layer, "weights_padding_cols", 0)
        if weights_padding_bytes:
            x_2d = torch.nn.functional.pad(x_2d, (0, weights_padding_bytes * 2))
        x_2d = x_2d.contiguous()

        from vllm.utils.flashinfer import flashinfer_mm_bf16_fp4

        out = flashinfer_mm_bf16_fp4(
            x_2d,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale,
        )
        out = slice_nvfp4_output(out, output_size)
        if bias is not None:
            out = out + bias
        return out.view(*output_shape)


class _FlashInferNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via the FlashInfer `mm_fp4` backends that take CUTLASS-padded
    weights and 128x4-swizzled block scales.

    Runs activations quantized with the checkpoint's static global scale, or
    with a dynamic global scale per token.
    """

    mm_backend: ClassVar[str]
    # Whether the GEMM takes one `alpha` per row, instead of a scalar.
    per_row_alpha: ClassVar[bool] = False

    def input_quant_key(self) -> QuantKey | None:
        """By convention, pre-quantized block scales use the swizzled layout.
        Per-token scales have no pre-quantized form."""
        return None if self.per_token_activation else kNvfp4Dynamic

    @property
    def per_token_activation(self) -> bool:
        return self.config.activation_quant_key == kNvfp4DynamicToken

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (
            kNvfp4Static,
            kNvfp4DynamicToken,
        ) or super()._supports_quant_scheme(weight_key, activation_key)

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        replace_parameter(
            layer, "weight_scale", swizzle_blockscale(layer.weight_scale.data)
        )
        padded_weight, _ = pad_nvfp4_weight_for_cutlass(layer.weight.data)
        replace_parameter(layer, "weight", padded_weight)
        if self.per_token_activation and self.per_row_alpha:
            base_scale = torch.full(
                (1,),
                NVFP4_PER_TOKEN_BASE_GLOBAL_SCALE,
                dtype=torch.float32,
                device=padded_weight.device,
            )
            replace_parameter(layer, "input_base_scale", base_scale)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.per_token_activation:
            assert isinstance(x, torch.Tensor)
            out = self._per_token_mm(layer, x)
            orig_shape = x.shape
        else:
            qa = self.prepare_input(layer, x)
            out = self._mm(layer, qa.data, qa.scale, layer.alpha, qa.orig_dtype)
            orig_shape = qa.orig_shape

        output_size = layer.output_size_per_partition
        out = slice_nvfp4_output(out, output_size)
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], output_size)

    def _mm(
        self,
        layer: torch.nn.Module,
        data: torch.Tensor,
        scale: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        return flashinfer_scaled_fp4_mm(
            data,
            layer.weight,
            scale,
            layer.weight_scale,
            alpha,
            out_dtype,
            backend=self.mm_backend,
        )

    def _per_token_mm(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """The GEMM with every row of `x` quantized with its own global scale."""
        from vllm.utils.flashinfer import flashinfer_nvfp4_quantize_per_token

        x_2d = x.reshape(-1, x.shape[-1])
        if padding := layer.weight.shape[1] * 2 - x.shape[-1]:
            x_2d = torch.nn.functional.pad(x_2d, (0, padding))
        weight_global_scale = layer.weight_global_scale.view(1)
        if self.per_row_alpha:
            data, scale, alpha = flashinfer_nvfp4_quantize_per_token(
                x_2d, layer.input_base_scale, weight_global_scale
            )
            return self._mm(layer, data, scale, alpha, x.dtype)
        data, scale, row_scale = flashinfer_nvfp4_quantize_per_token(x_2d)
        # Before the rescale the output can exceed the FP16 range.
        out = self._mm(layer, data, scale, weight_global_scale, torch.bfloat16)
        return (out * row_scale.unsqueeze(-1)).to(x.dtype)


class FlashInferCuteDslNvFp4LinearKernel(_FlashInferNvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's cutedsl backend."""

    backend = "flashinfer_cutedsl"
    mm_backend = "cute-dsl"
    per_row_alpha = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_device_capability_family(100):
            return False, "FlashInfer cutedsl requires sm_10x"
        if not has_flashinfer():
            return False, "FlashInfer required"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key == kNvfp4DynamicToken:
            capability = current_platform.get_device_capability()
            if capability is None or capability.to_int() not in (100, 103):
                return False, "per-token activation scales require sm_100 or sm_103"
        return True, None


class FlashInferCutlassNvFp4LinearKernel(_FlashInferNvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's CUTLASS wrapper."""

    backend = "flashinfer_cutlass"
    mm_backend = "cutlass"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
            cutlass_fp4_supported,
        )

        if (
            cutlass_fp4_supported()
            and current_platform.has_device_capability(100)
            and has_flashinfer()
        ):
            return True, None
        return False, "FlashInfer + >=sm_100 required"


class FlashInferTrtllmNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's TensorRT-LLM wrapper."""

    backend = "flashinfer_trtllm"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # FlashInfer's TRT-LLM FP4 GEMM only supports the SM100 family.
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            return False, "FlashInfer TRT-LLM NVFP4 GEMM requires CUDA sm_10x"
        if has_flashinfer():
            return True, None
        return False, "FlashInfer required"

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

        weight = layer.weight.data
        weight_scale = layer.weight_scale.data
        epilogue_tile_m = 128

        replace_parameter(
            layer,
            "weight",
            shuffle_matrix_a(weight.view(torch.uint8), epilogue_tile_m),
        )
        replace_parameter(
            layer,
            "weight_scale",
            shuffle_matrix_sf_a(weight_scale.view(torch.uint8), epilogue_tile_m)
            .reshape(weight_scale.shape)
            .view(torch.float8_e4m3fn),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        output_dtype = x.dtype
        output_shape = [*x.shape[:-1], output_size]

        x_fp4, x_blockscale = scaled_fp4_quant(
            x,
            layer.input_global_scale_inv,
            is_sf_swizzled_layout=True,
            backend="flashinfer-trtllm",
        )

        out = flashinfer_scaled_fp4_mm(
            x_fp4,
            layer.weight,
            x_blockscale,
            layer.weight_scale,
            layer.alpha,
            output_dtype,
            backend="trtllm",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*output_shape)


class FlashInferCudnnNvFp4LinearKernel(_FlashInferNvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's cuDNN wrapper."""

    backend = "flashinfer_cudnn"
    mm_backend = "cudnn"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda() and current_platform.has_device_capability(100)
        ):
            return False, "NVFP4 activation quantization requires CUDA sm_100+"
        if has_flashinfer():
            return True, None
        return False, "FlashInfer required"


class FlashInferB12xNvFp4LinearKernel(_FlashInferNvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's b12x CuTe DSL warp-level MMA kernel (SM12x)."""

    backend = "flashinfer_b12x"
    mm_backend = "b12x"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and has_flashinfer_b12x_gemm()
        ):
            return True, None
        return (
            False,
            (
                "FlashInfer b12x requires CUDA sm_12x and FlashInfer "
                "with Sm120BlockScaledDenseGemmKernel"
            ),
        )
