# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from typing import NamedTuple

import torch

from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.models.common.ops.sequence_parallel import (
    _has_fused_all_gather_matmul,
    can_sp_all_gather_matmul,
    sp_all_gather,
    sp_all_gather_matmul,
    sp_reduce_scatter,
)


@lru_cache
def _has_fused_matmul_reduce_scatter() -> bool:
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter")


def get_sp_fusion() -> tuple[bool, bool]:
    symm_mem = getattr(get_tp_group().device_communicator, "symm_mem_comm", None)
    if symm_mem is None or symm_mem.disabled:
        return False, False
    return _has_fused_all_gather_matmul(), _has_fused_matmul_reduce_scatter()


class Gemma4SPForward(NamedTuple):
    num_tokens: int
    fuse_ag_gemm: bool
    fuse_gemm_rs: bool

    def ag_gemm(self, linear: ColumnParallelLinear, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_ag_gemm and can_sp_all_gather_matmul(x, linear.weight):
            output = sp_all_gather_matmul(x, linear.weight)[: self.num_tokens]
            if linear.bias is not None and not linear.skip_bias_add:
                output = output + linear.bias
            return output
        output, _ = linear(sp_all_gather(x)[: self.num_tokens])
        return output

    def gemm_rs(self, linear: RowParallelLinear, x: torch.Tensor) -> torch.Tensor:
        weight = linear.weight
        if (
            self.fuse_gemm_rs
            and x.dtype == weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and not torch.cuda.is_current_stream_capturing()
        ):
            tp = get_tp_group()
            pad = (-x.shape[0]) % tp.world_size
            if pad:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad))
            output = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                x.contiguous(),
                weight.t(),
                "sum",
                scatter_dim=0,
                group_name=tp.device_group.group_name,
            )
            if linear.bias is not None and not linear.skip_bias_add:
                output = output + linear.bias
            return output

        bias = linear.bias if linear.tp_rank == 0 and not linear.skip_bias_add else None
        return sp_reduce_scatter(linear.quant_method.apply(linear, x, bias=bias))
