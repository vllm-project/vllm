# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
    _has_fused_all_gather_matmul,
    sp_all_gather,
    sp_all_gather_matmul,
)


class AgGemm:
    """All-gather of a sharded input followed by the linear's GEMM; works for
    any quant method. Subclasses fuse the all-gather with the GEMM."""

    def can_run(self, linear: LinearBase) -> bool:
        return isinstance(linear, ColumnParallelLinear) and not linear.gather_output

    def __call__(
        self, x: torch.Tensor, linear: LinearBase, num_tokens: int
    ) -> torch.Tensor:
        out, _ = linear(sp_all_gather(x)[:num_tokens])
        return out


class BF16AgGemm(AgGemm):
    """All-gather fused with an unquantized BF16 GEMM through symmetric memory
    when the shard is large enough."""

    # Measured on B60 TP4, Qwen3.5-27B (CI runs on B70): the fused all-gather
    # wins from 512 tokens per rank.
    min_tokens = 512

    def can_run(self, linear: LinearBase) -> bool:
        return (
            super().can_run(linear)
            and type(linear.quant_method) is UnquantizedLinearMethod
        )

    def should_run(self, x: torch.Tensor, linear: LinearBase) -> bool:
        weight = linear.weight
        return (
            x.shape[0] >= self.min_tokens
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and not torch.cuda.is_current_stream_capturing()
            and _has_fused_all_gather_matmul()
        )

    def __call__(
        self, x: torch.Tensor, linear: LinearBase, num_tokens: int
    ) -> torch.Tensor:
        if not self.should_run(x, linear):
            return super().__call__(x, linear, num_tokens)
        out = sp_all_gather_matmul(x, linear.weight)[:num_tokens]
        if linear.bias is not None and not linear.skip_bias_add:
            out = out + linear.bias
        return out


_ag_gemms: list[AgGemm] | None = None


def get_ag_gemm(linear: LinearBase) -> AgGemm:
    global _ag_gemms
    if _ag_gemms is None:
        # Priority order; the unfused `AgGemm` comes last as the fallback.
        _ag_gemms = [BF16AgGemm(), AgGemm()]
    ag_gemm = next((g for g in _ag_gemms if g.can_run(linear)), None)
    if ag_gemm is None:
        raise ValueError(f"No SP AG-GEMM for {linear}")
    return ag_gemm
