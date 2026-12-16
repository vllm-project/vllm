# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter


def gemm_rs(
    linear: RowParallelLinear, x: torch.Tensor, fused: bool = True
) -> torch.Tensor:
    weight = linear.weight
    if fused and weight.dtype == torch.float8_e4m3fn:
        from ..fp8_sequence_parallel import fp8_gemm_rs

        result = fp8_gemm_rs(linear, x)
        if result is not None:
            return result
    if (
        fused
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
