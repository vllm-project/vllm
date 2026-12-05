# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.ir.ops
from vllm.config import VllmConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)

from ..vllm_inductor_pass import (
    VllmFusionPatternMatcherPass,
    VllmPatternReplacement,
)
from .matcher_utils import MatcherQuantFP8


def _quant_rms_norm(
    quant: MatcherQuantFP8, x: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # Per-token quant is invariant to the per-token RMS factor, so it moves into
    # the scale and the amax no longer waits for the variance.
    result, scale = quant(x * weight)
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    return result, scale * rstd


class RMSNormDynamicQuantRewritePattern(VllmPatternReplacement):
    def __init__(self, epsilon: float, flatten: bool) -> None:
        self.epsilon = epsilon
        # Input with leading dims flattened before the quant (Transformers backend).
        self.flatten = flatten
        self.quant = MatcherQuantFP8(kFp8DynamicTokenSym, enabled=False)

    @property
    def pattern(self):
        def _pattern(
            input: torch.Tensor, weight: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rms = vllm.ir.ops.rms_norm(input, weight, self.epsilon)
            if self.flatten:
                rms = rms.reshape(-1, rms.shape[-1])
            return self.quant(rms)

        return _pattern

    @property
    def replacement(self):
        def _replacement(
            input: torch.Tensor, weight: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if self.flatten:
                input = input.reshape(-1, input.shape[-1])
            return _quant_rms_norm(self.quant, input.float(), weight, self.epsilon)

        return _replacement

    def get_inputs(self) -> list[torch.Tensor]:
        return [
            self.empty_bf16(*((1, 5, 16) if self.flatten else (5, 16))),  # input
            self.empty_bf16(16),  # weight
        ]


class FusedAddRMSNormDynamicQuantRewritePattern(VllmPatternReplacement):
    def __init__(self, epsilon: float) -> None:
        self.epsilon = epsilon
        self.quant = MatcherQuantFP8(kFp8DynamicTokenSym, enabled=False)

    @property
    def pattern(self):
        def _pattern(
            input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rms, residual = vllm.ir.ops.fused_add_rms_norm(
                input, residual, weight, self.epsilon
            )
            result, scale = self.quant(rms)
            return result, residual, scale

        return _pattern

    @property
    def replacement(self):
        def _replacement(
            input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = input.float() + residual.float()
            result, scale = _quant_rms_norm(self.quant, x, weight, self.epsilon)
            return result, x.to(input.dtype), scale

        return _replacement

    def get_inputs(self) -> list[torch.Tensor]:
        return [
            self.empty_bf16(5, 16),  # input
            self.empty_bf16(5, 16),  # residual
            self.empty_bf16(16),  # weight
        ]


class RMSNormDynamicQuantRewritePass(VllmFusionPatternMatcherPass):
    """Rewrite native RMSNorm + FP8 dynamic per-token quant so that Inductor's
    fused kernel reads each row twice instead of three times, like static quant.
    """

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "rmsnorm_dynamic_quant_rewrite_pass")

        for epsilon in [1e-5, 1e-6]:
            self.register(FusedAddRMSNormDynamicQuantRewritePattern(epsilon))
            for flatten in [True, False]:
                self.register(RMSNormDynamicQuantRewritePattern(epsilon, flatten))

        self.dump_patterns(config, self.pm_pass)
