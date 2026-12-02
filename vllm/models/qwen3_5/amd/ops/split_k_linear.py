# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""o_proj / out_proj GEMM that leaves AITER's split-K partials for the next norm."""

import torch

from vllm import envs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_dispatch

# o_proj / out_proj leave split-K partials for the next norm up to this many tokens.
SPLIT_K_NORM_MAX_TOKENS = 256


class SplitKPartialsLinearMethod(UnquantizedLinearMethod):
    """Unquantized GEMM that returns a split-K AITER Triton GEMM's fp32 partials
    ([num_ksplit, M, N]) unreduced, for the following norm to reduce."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            envs.VLLM_BATCH_INVARIANT
            or not x.is_cuda
            or x.dim() != 2
            or x.shape[0] > SPLIT_K_NORM_MAX_TOKENS
        ):
            return super().apply(layer, x, bias)
        return rocm_unquantized_gemm_dispatch(x, layer.weight, bias, skip_reduce=True)
