# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.linear import LinearBase, RowParallelLinear
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter


class GemmRs:
    """Row-parallel GEMM followed by a reduce-scatter; works for any quant
    method. The GEMM goes through the linear's quant method, so the linear's
    own all-reduce is skipped. Subclasses fuse the GEMM with the reduce-scatter;
    none exists yet since `symm_mem.fused_matmul_reduce_scatter` showed no gain.
    """

    def can_run(self, linear: LinearBase) -> bool:
        return isinstance(linear, RowParallelLinear) and linear.input_is_parallel

    def __call__(self, x: torch.Tensor, linear: LinearBase) -> torch.Tensor:
        # As in `RowParallelLinear.forward`: only rank 0 adds the bias.
        bias = None if linear.tp_rank > 0 or linear.skip_bias_add else linear.bias
        return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))


_gemm_rss: list[GemmRs] | None = None


def get_gemm_rs(linear: LinearBase) -> GemmRs:
    global _gemm_rss
    if _gemm_rss is None:
        # Priority order; the unfused `GemmRs` comes last as the fallback.
        _gemm_rss = [GemmRs()]
    gemm_rs = next((g for g in _gemm_rss if g.can_run(linear)), None)
    if gemm_rs is None:
        raise ValueError(f"No SP GEMM-RS for {linear}")
    return gemm_rs
