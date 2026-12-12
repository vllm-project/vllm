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
from torch._higher_order_ops.auto_functionalize import auto_functionalized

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

        self.min_tokens = config.compilation_config.pass_config.quack_swiglu_min_tokens
        for dtype in (torch.bfloat16, torch.float16):
            self.register(LinearSiluMulPattern(dtype))
        # The skinny-GEMM op only takes BF16 weights.
        self.register(LinearSiluMulPattern(torch.bfloat16, _skinny))
        self.dump_patterns(config, self.pm_pass)

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        return compile_range.start >= self.min_tokens


class Nvfp4LinearSiluMulQuantPattern(VllmPatternReplacement):
    """NVFP4 gate_up (`flashinfer_mm_fp4`, cute-dsl) -> `silu_and_mul_nvfp4_quant`.

    Matches the graph after ActivationQuantFusionPass has fused SiLU-and-mul
    with the NVFP4 quantization of its output.
    """

    def __init__(self, min_tokens: int) -> None:
        self.min_tokens = min_tokens

    def get_inputs(self) -> list[torch.Tensor]:
        # M=5, K=64, N=2*I=64: the fake impls only need consistent shapes.
        return [
            self.empty(5, 16, dtype=torch.uint8),  # result (M, I/2)
            self.empty(128, 1, dtype=torch.int32),  # result block scale
            self.empty(5, 32, dtype=torch.uint8),  # x_fp4 (M, K/2)
            self.empty(128, 4, dtype=torch.float8_e4m3fn),  # x block scale
            self.empty(64, 32, dtype=torch.uint8),  # weight (N, K/2)
            self.empty(128, 4, dtype=torch.float8_e4m3fn),  # weight block scale
            self.empty(1, dtype=torch.float32),  # alpha
            self.empty(1, dtype=torch.float32),  # output global scale
        ]

    @property
    def pattern(self):
        def _pattern(result, result_sf, x_fp4, x_sf, w, w_sf, alpha, out_gs):
            gate_up = torch.ops.vllm.flashinfer_mm_fp4.default(
                x_fp4,
                torch.ops.aten.permute.default(w, [1, 0]),
                x_sf,
                torch.ops.aten.permute.default(w_sf, [1, 0]),
                alpha,
                torch.bfloat16,
                False,
                "cute-dsl",
            )
            at = auto_functionalized(
                torch.ops._C.silu_and_mul_nvfp4_quant.default,
                result=result,
                result_block_scale=result_sf,
                input=gate_up,
                input_global_scale=out_gs,
            )
            return at[1], at[2]

        return _pattern

    @property
    def replacement(self):
        def _replacement(result, result_sf, x_fp4, x_sf, w, w_sf, alpha, out_gs):
            at = auto_functionalized(
                torch.ops.vllm.quack_nvfp4_gemm_swiglu.default,
                result=result,
                result_block_scale=result_sf,
                x_fp4=x_fp4,
                x_block_scale=x_sf,
                weight=w,
                weight_block_scale=w_sf,
                alpha=alpha,
                output_global_scale=out_gs,
                min_tokens=self.min_tokens,
            )
            return at[1], at[2]

        return _replacement


class QuackNvfp4SwigluFusionPass(VllmFusionPatternMatcherPass):
    """Replace NVFP4 gate_up GEMM + SiLU-and-mul + NVFP4 quant with one QuACK
    gated GEMM that writes the quantized activation for down_proj.

    Applies on every compile range; the op itself keeps the original kernels
    below `quack_swiglu_nvfp4_min_tokens` (see quack_swiglu.py)."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config, "quack_nvfp4_swiglu_fusion_pass")
        # Registers torch.ops.vllm.quack_nvfp4_gemm_swiglu and flashinfer_mm_fp4.
        from vllm.model_executor.layers import quack_swiglu  # noqa: F401
        from vllm.utils import flashinfer  # noqa: F401

        pass_config = config.compilation_config.pass_config
        self.register(
            Nvfp4LinearSiluMulQuantPattern(pass_config.quack_swiglu_nvfp4_min_tokens)
        )
        self.dump_patterns(config, self.pm_pass)
