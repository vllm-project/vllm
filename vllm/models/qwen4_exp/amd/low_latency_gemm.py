# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp GEMM selection on AMD CDNA3 with 304 CUs (MI300X / MI325X).

Linear layers whose local `(N, K)` shape has rows in AITER's tuned A16W16
table for this device use AITER `tgemm` at token counts with a tuned row.
Other token counts use the standard ROCm linear implementation.
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import (
    lmhead_skinny_guard_permits,
    rocm_unquantized_gemm_impl,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units

# CU counts whose AITER rows were measured end to end with this hook: 304 on
# MI325X (MI300X shares the 304-CU rows). AITER also ships rows for other CDNA3
# parts, e.g. 80-CU MI308X.
_MEASURED_CU_COUNTS = (304,)
# The standard path serves up to this many tokens with the wvSplitK and LLMM1
# skinny kernels, except weights the LM-head guard sends to the generic GEMM.
_SKINNY_MAX_TOKENS = 5


class Qwen4ExpTgemmLinearMethod(UnquantizedLinearMethod):
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None:
            return qwen4_exp_rocm_tgemm(x, layer.weight)
        return super().apply(layer, x, bias)


class Qwen4ExpTgemmEmbeddingMethod(UnquantizedEmbeddingMethod):
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None:
            return qwen4_exp_rocm_tgemm(x, layer.weight)
        return super().apply(layer, x, bias)


def qwen4_exp_rocm_tgemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    num_tokens = x.numel() // x.shape[-1]
    skinny = num_tokens <= _SKINNY_MAX_TOKENS and lmhead_skinny_guard_permits(
        weight, num_tokens
    )
    if not skinny and rocm_aiter_ops.is_tgemm_tuned(
        num_tokens, weight.shape[0], weight.shape[1], x.dtype
    ):
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(x, weight)
    return rocm_unquantized_gemm_impl(x, weight)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    """On 304-CU CDNA3, route linears with tuned AITER rows to `tgemm`."""
    if (
        envs.VLLM_BATCH_INVARIANT
        or dtype != torch.bfloat16
        or not current_platform.is_rocm()
        or not rocm_aiter_ops.is_linear_enabled()
    ):
        return
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 3 or num_compute_units() not in _MEASURED_CU_COUNTS:
        return

    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        is_head = (
            isinstance(child, ParallelLMHead)
            and type(child.quant_method) is UnquantizedEmbeddingMethod
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        if not rocm_aiter_ops.is_tgemm_shape_tuned(
            weight.shape[0], weight.shape[1], dtype
        ):
            continue
        if is_linear:
            child.quant_method = Qwen4ExpTgemmLinearMethod()
        else:
            child.quant_method = Qwen4ExpTgemmEmbeddingMethod()
