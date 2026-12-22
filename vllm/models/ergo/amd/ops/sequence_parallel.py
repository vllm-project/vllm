# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter


def sp_reduce_scatter_fp32(x: torch.Tensor) -> torch.Tensor:
    """`sp_reduce_scatter` with the 16-bit partials summed in FP32 and rounded
    once, as the fused all-reduce boundaries of the replicated stream do.

    AITER's custom reduce-scatter reads the 16-bit partials and accumulates in
    FP32, so where the TP group runs it (as it does the TP all-gather) this
    moves no more bytes than a 16-bit reduce-scatter. Elsewhere the partials
    are reduced as FP32 copies.
    """
    comm = get_tp_group().device_communicator
    aiter = getattr(comm, "aiter_ar_comm", None)
    use_aiter = getattr(comm, "use_aiter_tp_all_gather", False)
    if use_aiter and aiter is not None and not aiter.disabled:
        tp_size = get_tensor_model_parallel_world_size()
        sp_pad = (-x.shape[0]) % tp_size
        padded = torch.nn.functional.pad(x, (0, 0, 0, sp_pad)) if sp_pad else x
        padded = padded.contiguous()
        if aiter.should_custom_rs(padded, 0):
            out = padded.new_empty((padded.shape[0] // tp_size, *padded.shape[1:]))
            aiter.custom_reduce_scatter(padded, out, dim=0)
            return out
    return sp_reduce_scatter(x.float()).to(x.dtype)


def sp_gather_rows(
    x: torch.Tensor, index: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """`sp_all_gather(x)[:num_tokens]`, valid only in the rows `index`."""
    chunk = x.shape[0]
    local = index - get_tensor_model_parallel_rank() * chunk
    elsewhere = (local < 0) | (local >= chunk)
    # Exact: every other rank adds zeros.
    picked = x[local.clamp(0, chunk - 1)].masked_fill_(elsewhere[:, None], 0)
    out = x.new_empty(num_tokens, x.shape[1])
    out[index] = tensor_model_parallel_all_reduce(picked)
    return out
