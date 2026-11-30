# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse an unquantized gate_up GEMM with SiLU-and-mul into one QuACK gated
GEMM (`torch.ops.vllm.quack_gemm_swiglu`).

Matches `gemm(x, W) -> silu_and_mul`, where the GEMM is either
`linear` or vLLM's skinny-GEMM op (used for BF16 weights that have a skinny
plan), and SiluAndMul is in either its custom-op or native form. Quantized
linears lower to other ops and do not match.

The pass only runs on compile ranges whose smallest batch is at least
`PassConfig.quack_swiglu_min_tokens`: QuACK's gated GEMM has no split-K, so
at small batches vLLM's existing GEMMs are faster. Graphs for smaller batches
are compiled exactly as without this pass.
"""

import torch

from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.logger import init_logger

from ..vllm_inductor_pass import VllmFusionPatternMatcherPass, VllmPatternReplacement
from .matcher_utils import MatcherSiluAndMul

logger = init_logger(__name__)


def _linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(x, w)


def _skinny(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, w)


class LinearSiluMulPattern(VllmPatternReplacement):
    def __init__(self, dtype: torch.dtype, gemm=_linear) -> None:
        self.dtype = dtype
        self.gemm = gemm
        self.silu_and_mul_matcher = MatcherSiluAndMul()

    def get_inputs(self) -> list[torch.Tensor]:
        return [
            self.empty(5, 16, dtype=self.dtype),
            self.empty(64, 16, dtype=self.dtype),
        ]

    @property
    def pattern(self):
        def _pattern(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return self.silu_and_mul_matcher(self.gemm(x, w))

        return _pattern

    @property
    def replacement(self):
        def _replacement(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.ops.vllm.quack_gemm_swiglu(x, w)

        return _replacement


class QuackSwigluFusionPass(VllmFusionPatternMatcherPass):
    """Replace linear + SiLU-and-mul with QuACK's fused gated GEMM."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "quack_swiglu_fusion_pass")
        # Registers torch.ops.vllm.quack_gemm_swiglu.
        # Registers torch.ops.vllm.cuda_skinny_unquantized_gemm.
        from vllm.model_executor.layers import (
            quack_swiglu,  # noqa: F401
            utils,  # noqa: F401
        )

        self.min_tokens = quack_swiglu.resolved_min_tokens(
            config.compilation_config.pass_config
        )
        for dtype in (torch.bfloat16, torch.float16):
            self.register(LinearSiluMulPattern(dtype))
        # The skinny-GEMM op only takes BF16 weights.
        self.register(LinearSiluMulPattern(torch.bfloat16, _skinny))
        self.dump_patterns(config, self.pm_pass)

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.start >= self.min_tokens
