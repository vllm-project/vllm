# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig

# Qwen3-Coder-Next, Qwen3.5-397B, GLM-4.7, DeepSeek-R1: hidden size, shared expert size
_TIMED_INTERMEDIATE_SIZES = {2048: 512, 4096: 1024, 5120: 1536, 7168: 2048}
_TIMED_SHAPES = {
    shape
    for hidden, intermediate in _TIMED_INTERMEDIATE_SIZES.items()
    for gpus in (1, 2, 4, 8)
    for shape in ((2 * intermediate // gpus, hidden), (hidden, intermediate // gpus))
}


class DequantizedMxfp4LinearKernel(MxFp4LinearKernel):
    backend = "torch"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm"
        from vllm.platforms.rocm import on_gfx942

        if not on_gfx942():
            return False, "only for gfx942, which has no MXFP4 instructions"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if not config.is_shared_expert:
            return False, "only used for the shared experts of a MoE layer"
        if config.weight_shape not in _TIMED_SHAPES:
            return False, f"not timed against emulation for {config.weight_shape}"
        if not has_quark():
            return False, "amd-quark package not available"
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = dequant_mxfp4(layer.weight, layer.weight_scale, torch.bfloat16)
        replace_parameter(layer, "weight", weight.contiguous())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight.to(x.dtype), bias)
