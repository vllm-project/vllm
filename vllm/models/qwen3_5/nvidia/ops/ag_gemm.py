# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.common.ops.sequence_parallel import (
    can_sp_all_gather_matmul,
    sp_all_gather,
    sp_all_gather_matmul,
)


def ag_gemm(
    linear: ColumnParallelLinear,
    x: torch.Tensor,
    num_tokens: int,
    fused: bool,
) -> torch.Tensor:
    if fused and can_sp_all_gather_matmul(x, linear.weight):
        output = sp_all_gather_matmul(x, linear.weight)[:num_tokens]
        if linear.bias is not None and not linear.skip_bias_add:
            output = output + linear.bias
        return output
    output, _ = linear(sp_all_gather(x)[:num_tokens])
    return output
