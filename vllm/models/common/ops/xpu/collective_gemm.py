# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.model_executor.layers.linear import LinearBase


def resolve_quant_kernel(linear: LinearBase) -> Any:
    """The kernel that runs `linear`'s GEMM, or `None`."""
    method = linear.quant_method
    owners = (method, getattr(method, "scheme", None), getattr(linear, "scheme", None))
    for name in ("kernel", "fp8_linear"):
        for owner in owners:
            if (kernel := getattr(owner, name, None)) is not None:
                return kernel
    return None


def linear_bias(linear: LinearBase) -> torch.Tensor | None:
    return None if linear.skip_bias_add else linear.bias


def row_parallel_bias(linear: LinearBase) -> torch.Tensor | None:
    if linear.tp_rank > 0 or linear.skip_bias_add:
        return None
    return linear.bias
