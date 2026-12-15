# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 linear backed by ZenDNN's E2M1 kernel, through zentorch, on AMD Zen CPUs.

vLLM's own CPU MXFP4 linear kernel needs AMX, which Zen does not have, so
without this a dense MXFP4 checkpoint fails kernel selection there.
"""

import torch

from vllm.model_executor.kernels.linear.zentorch_utils import (
    check_w4_group_shape,
    has_zentorch_op,
    is_zentorch_e2m1_supported,
    w4_group_linear,
    w4_group_scale_from_e8m0,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
    kMxfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig


class ZentorchMxFp4LinearKernel(MxFp4LinearKernel):
    """MXFP4 linear served by ZenDNN's E2M1 kernel, weights left four-bit.

    E2M1 codes and E8M0 exponents both go through as the checkpoint stores
    them; only the scales are transposed to the kernel's {G, N}.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not has_zentorch_op(["zentorch_dynamic_qlinear"]):
            return False, "requires a Zen CPU with zentorch loaded"
        return is_zentorch_e2m1_supported()

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # The kernel quantizes bf16 activations to int8 per token itself, so a
        # W4A4 checkpoint's MXFP4 activations are a fallback, not what runs.
        return kInt8DynamicTokenSym

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key not in (None, kMxfp4Dynamic):
            return False, "only MXFP4 or unquantized activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        e8m0 = layer.weight_scale.data
        n, packed_k = layer.weight.shape
        check_w4_group_shape(n, packed_k * 2, e8m0.shape[-1])

        replace_parameter(layer, "weight_scale", w4_group_scale_from_e8m0(e8m0))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return w4_group_linear(layer.weight, layer.weight_scale, x, bias)
