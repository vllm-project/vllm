# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import ClassVar

import torch

from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
    shape_dynamic_skinny_fp8_block_gemm,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm_plans import (
    get_skinny_fp8_block_gemm_plan,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledDynamicMMLinearKernel,
    Fp8BlockScaledMMLinearKernel,
)
from .flashinfer import (
    FlashInferTrtllmFp8BlockScaledDynamicKernel,
    _trtllm_cutlass_fp8_block_gemm_impl,
)
from .ScaledMMLinearKernel import FP8ScaledMMLinearLayerConfig


class CuteDslSkinnyFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """CuTe DSL skinny block-FP8 GEMM for the token counts that the measured
    plan of the weight's `(N, K)` lists (see skinny_fp8_block_gemm_plans.py).
    It is the planned branch of `CuteDslSkinnyFp8BlockScaledDynamicKernel`."""

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        act_scale_descriptor = config.activation_quant_key.scale
        self.quant_fp8 = QuantFP8(
            static=act_scale_descriptor.static,
            group_shape=act_scale_descriptor.group_shape,
            num_token_padding=self.get_output_padding(),
            use_ue8m0=False,
            column_major_scales=True,
        )
        plan = get_skinny_fp8_block_gemm_plan(*config.weight_shape)
        assert plan is not None
        # Compiled before CUDA graph capture.
        shape_dynamic_skinny_fp8_block_gemm.request_warmup_configs(
            torch.bfloat16, plan.values()
        )

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_cuda():
            return False, "only cuda devices are supported."
        if not shape_dynamic_skinny_fp8_block_gemm.is_available():
            return False, "the CuTe DSL skinny GEMM is not available."
        return True, None

    @classmethod
    def can_implement(cls, config: FP8ScaledMMLinearLayerConfig):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason
        if config.out_dtype != torch.bfloat16:
            return False, "Supports only BF16 output."
        if config.activation_quant_key.scale.group_shape != GroupShape(1, 128):
            return False, "Supports only dynamic group-128 activation quantization."
        if config.weight_quant_key.scale.group_shape != GroupShape(128, 128):
            return False, "Supports only 128x128 weight blocks."
        if get_skinny_fp8_block_gemm_plan(*config.weight_shape) is None:
            return False, f"No skinny plan for {config.weight_shape} on this device."
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        return _skinny_fp8_block_gemm_op(A, B, As, Bs)


class CuteDslSkinnyFp8BlockScaledDynamicKernel(Fp8BlockScaledDynamicMMLinearKernel):
    """Block-FP8 GEMM that runs the CuTe DSL skinny GEMM at the token counts
    its measured plan lists and `FlashInferTrtllmFp8BlockScaledDynamicKernel`
    otherwise. The branch is chosen per call inside a custom op, so each CUDA
    graph size gets its kernel."""

    base_type: ClassVar[type[CuteDslSkinnyFp8BlockScaledMMKernel]] = (
        CuteDslSkinnyFp8BlockScaledMMKernel
    )
    fallback_type: ClassVar[type[FlashInferTrtllmFp8BlockScaledDynamicKernel]] = (
        FlashInferTrtllmFp8BlockScaledDynamicKernel
    )

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        self.base: CuteDslSkinnyFp8BlockScaledMMKernel
        self.fallback: FlashInferTrtllmFp8BlockScaledDynamicKernel
        # Both branches take column-major group-128 activation scales.
        self.quant_fp8 = self.fallback.quant_fp8

    def input_quant_key(self) -> QuantKey | None:
        """Same producer-quantized activations as the fallback kernel."""
        key = self.config.activation_quant_key
        if key == kFp8Dynamic128Sym and self.get_output_padding() is None:
            return key
        return None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        return _skinny_fp8_block_gemm_op(A, B, As, Bs)


def _skinny_fp8_block_gemm_impl(
    A: torch.Tensor, B: torch.Tensor, As: torch.Tensor, Bs: torch.Tensor
) -> torch.Tensor:
    m, k = A.shape
    plan = get_skinny_fp8_block_gemm_plan(B.shape[0], k)
    config = None if plan is None else plan.get(m)
    if (
        config is not None
        and (m == 1 or As.stride(0) == 1)
        and A.is_contiguous()
        and B.is_contiguous()
        and Bs.is_contiguous()
    ):
        return shape_dynamic_skinny_fp8_block_gemm(A, As, B, Bs, config, torch.bfloat16)
    return _trtllm_cutlass_fp8_block_gemm_impl(A, B, As, Bs)


def _skinny_fp8_block_gemm_fake(
    A: torch.Tensor, B: torch.Tensor, As: torch.Tensor, Bs: torch.Tensor
) -> torch.Tensor:
    return A.new_empty((A.shape[0], B.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    "cute_dsl_skinny_fp8_block_gemm",
    _skinny_fp8_block_gemm_impl,
    fake_impl=_skinny_fp8_block_gemm_fake,
)
_skinny_fp8_block_gemm_op = eager_bypass_custom_op(
    "cute_dsl_skinny_fp8_block_gemm", _skinny_fp8_block_gemm_impl
)
