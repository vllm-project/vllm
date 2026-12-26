# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.distributed

from .parallel_state import get_tp_group


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    tp_group = get_tp_group()
    comm = tp_group.device_communicator
    if (
        input_.dtype != torch.bfloat16
        or comm is None
        or not comm.all_reduce_rounds_per_rank
    ):
        return tp_group.all_reduce(input_)
    # FP16 is as wide as BF16 and keeps three more bits of the running sum. The scale
    # raises its limit from 65504 to 4.2e6. Casting here, not in the communicator,
    # lets torch.compile fuse the casts.
    summed = tp_group.all_reduce((input_ * 2**-6).to(torch.float16))
    return (summed.to(torch.float32) * 2**6).to(torch.bfloat16)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_tp_group().all_gather(input_, dim)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Reduce-Scatter the input tensor across model parallel group."""
    return get_tp_group().reduce_scatter(input_, dim)


def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    return get_tp_group().gather(input_, dst, dim)


def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)
