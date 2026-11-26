# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.models.common.ops.sequence_parallel import (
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


def _can_fuse_gemm_rs(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and not torch.cuda.is_current_stream_capturing()
        and _has_fused_matmul_reduce_scatter()
    )


def _fused_gemm_rs(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    tp = get_tp_group()
    pad = (-x.shape[0]) % tp.world_size
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))
    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x.contiguous(),
        weight.t(),
        "sum",
        scatter_dim=0,
        group_name=tp.device_group.group_name,
    )


def cuda_sp_linear_forward(
    linear: LinearBase,
    sp_num_tokens: Callable[[], int | None],
    *,
    use_fusion: bool,
) -> Callable[[torch.Tensor], Any]:
    """Install an SP boundary while preserving the linear's return and bias API."""
    if isinstance(linear, RowParallelLinear):
        assert linear.input_is_parallel
    else:
        assert isinstance(linear, ColumnParallelLinear) and not linear.gather_output
    can_fuse = use_fusion and type(linear.quant_method) is UnquantizedLinearMethod
    linear_forward = linear.forward

    def forward(x: torch.Tensor) -> Any:
        num_tokens = sp_num_tokens()
        if num_tokens is None:
            return linear_forward(x)

        if isinstance(linear, RowParallelLinear):
            fused = can_fuse and _can_fuse_gemm_rs(x, linear.weight)
            if fused:
                output = _fused_gemm_rs(x, linear.weight)
            else:
                bias = (
                    linear.bias
                    if linear.tp_rank == 0 and not linear.skip_bias_add
                    else None
                )
                output = sp_reduce_scatter(
                    linear.quant_method.apply(linear, x, bias=bias)
                )
        elif can_fuse and can_sp_all_gather_matmul(x, linear.weight):
            fused = True
            output = sp_all_gather_matmul(x, linear.weight)[:num_tokens]
        else:
            return linear_forward(sp_all_gather(x)[:num_tokens])

        if fused and linear.bias is not None and not linear.skip_bias_add:
            output = output + linear.bias
        if not linear.return_bias:
            return output
        return output, linear.bias if linear.skip_bias_add else None

    return forward


def can_use_cuda_sp_fusion() -> bool:
    """Use fused kernels only when every TP rank initialized symmetric memory."""
    tp = get_tp_group()
    symm_mem = getattr(tp.device_communicator, "symm_mem_comm", None)
    ready = torch.tensor(
        int(symm_mem is not None and not symm_mem.disabled), device="cpu"
    )
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    return bool(ready.item())
