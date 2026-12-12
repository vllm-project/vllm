# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
    kMxfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig
from .emulation import EmulationMxfp4LinearKernel


def _quant_dequant_fp8_per_token(x: torch.Tensor) -> torch.Tensor:
    from vllm import _custom_ops as ops

    quantized, scale = ops.scaled_fp8_quant(
        x.reshape(-1, x.shape[-1]).contiguous(), use_per_token_if_dynamic=True
    )
    return (quantized.to(x.dtype) * scale).to(x.dtype).reshape(x.shape)


class Rdna4Mxfp4EmulationLinearKernel(EmulationMxfp4LinearKernel):
    """Emulate per-token FP8 activations with MXFP4 weights on RDNA4."""

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        MxFp4LinearKernel.__init__(self, config)
        self.quant_dequant_func = _quant_dequant_fp8_per_token

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_rdna4

            if on_rdna4():
                return True, None
        return False, "per-token FP8 emulation with MXFP4 weights requires ROCm RDNA4"

    @classmethod
    def _supports_quant_scheme(
        cls,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key == kFp8DynamicTokenSym

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key != kFp8DynamicTokenSym:
            return False, "only supports per-token FP8 activations"
        if not has_quark():
            return False, "amd-quark package not available"
        return True, None
