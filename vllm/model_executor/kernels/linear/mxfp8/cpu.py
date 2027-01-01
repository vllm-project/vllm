# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _cpu_ops as ops
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

# float8_linear_prepack_cpu tiles N in blocks of 32.
_BLOCK_N = 32


class CPUMxfp8W8A8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 GEMM via the AMX-FP8 W8A8 kernel on CPU.

    The per-32 E8M0 weight scales are passed as per-group fp32 scales, so the
    weights are used exactly; activations are quantized to FP8 per token.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if current_platform.get_cpu_architecture() != CpuArchEnum.X86:
            return False, "requires x86 CPU."
        if not ops.cpu_has_amx_fp8():
            return False, "requires native AMX-FP8 hardware (Diamond Rapids)."
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return kFp8DynamicTokenSym

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        n = config.weight_shape[0]
        if n % _BLOCK_N != 0:
            return False, f"requires output dim (N={n}) to be a multiple of 32."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        packed_weight, packed_scale = torch.ops._C.float8_linear_prepack_cpu(
            layer.weight.data, _upcast_e8m0_to_fp32(layer.weight_scale.data)
        )
        replace_parameter(layer, "weight", packed_weight)
        replace_parameter(layer, "weight_scale", packed_scale)
        # The kernel reads the bias as fp32.
        if getattr(layer, "bias", None) is not None and not getattr(
            layer, "skip_bias_add", False
        ):
            replace_parameter(layer, "bias", layer.bias.data.float())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        out = ops.fp8_scaled_mm_with_quant(
            x_2d, None, True, layer.weight, layer.weight_scale, bias, x.dtype
        )
        return out.reshape(*x.shape[:-1], out.size(-1))


class CPUMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 weights dequantized to BF16 at load, then the CPU BF16 GEMM.

    E4M3 values times a power of two are exact in BF16, so this is lossless.
    """

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp8Static and activation_key in (None, kMxfp8Dynamic)

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = dequant_mxfp8_to_bf16(layer.weight.data, layer.weight_scale.data)
        replace_parameter(layer, "weight", weight.to(layer.params_dtype))
        dispatch_cpu_unquantized_gemm(layer, remove_weight=True)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return layer.cpu_linear(x, layer.weight, bias)
