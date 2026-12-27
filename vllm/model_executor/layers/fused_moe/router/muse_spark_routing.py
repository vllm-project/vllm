# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

_NUM_EXPERTS = 256
_TOPK = 8


def can_use_muse_spark_routing(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
) -> bool:
    return (
        current_platform.is_cuda()
        and gating_output.dtype == torch.float32
        and gating_output.ndim == 2
        and gating_output.shape[1] == _NUM_EXPERTS
        and gating_output.stride(0) >= _NUM_EXPERTS
        and gating_output.stride(0) % 4 == 0
        and gating_output.stride(1) == 1
        and gating_output.storage_offset() % 4 == 0
        and correction_bias is not None
        and correction_bias.dtype == torch.float32
        and correction_bias.shape == (_NUM_EXPERTS,)
        and correction_bias.is_contiguous()
        and correction_bias.storage_offset() % 4 == 0
        and topk == _TOPK
        and renormalize
        and indices_dtype in (torch.int32, torch.int64)
    )


def muse_spark_routing(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (gating_output.shape[0], _TOPK)
    topk_weights = gating_output.new_empty(shape)
    topk_ids = gating_output.new_empty(shape, dtype=indices_dtype)
    ops.muse_spark_routing(
        topk_weights,
        topk_ids,
        gating_output,
        correction_bias,
        multiplier=1.0,
        route_scale=routed_scaling_factor,
        division_eps=1e-15,
        is_padding=is_padding,
    )
    return topk_weights, topk_ids
