# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Availability and topology queries for PCLB ops in `torch.ops._moe_C`."""

import torch

from vllm.platforms import current_platform


def pclb_ops_available() -> bool:
    """Return whether the PCLB ops are registered."""
    current_platform.import_kernels()
    return hasattr(torch.ops._moe_C, "pclb_route_tp")


def pclb_supported(ep_size: int, num_experts: int) -> bool:
    """Return whether the kernels are built for `(ep_size, num_experts)`."""
    return torch.ops._moe_C.pclb_supported.default(ep_size, num_experts)
