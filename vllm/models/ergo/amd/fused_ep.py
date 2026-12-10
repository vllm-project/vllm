# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from vllm.config import CUDAGraphMode
from vllm.distributed import GroupCoordinator, get_ep_group
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes

if TYPE_CHECKING:
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import (  # noqa: E501
        ExpertParallel,
        ExpertWeights,
    )

ROUTES = AmdKernelsRoutes(
    "ergo",
    ("ergo_fused_ep8", "ergo_flat_router"),
    needs={"ergo_flat_router": ("ergo_fused_ep8",)},
)


@cache
def amd_kernels_fused_ep() -> ModuleType | None:
    try:
        kernel = import_module(
            "amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8"
        )
    except ImportError:
        return None
    if (
        not hasattr(kernel, "ExpertParallel")
        or not hasattr(getattr(kernel, "ExpertWeights", None), "from_shuffled")
        or not getattr(getattr(kernel, "host", None), "MAX_TOKENS", 0)
    ):
        return None
    return kernel


_workspaces: WeakKeyDictionary[GroupCoordinator, "ExpertParallel"] = WeakKeyDictionary()


def get_fused_ep_workspace(
    kernel: ModuleType, weights: "ExpertWeights"
) -> "ExpertParallel":
    """Create and warm up a workspace collectively before graph capture."""
    group = get_ep_group()
    workspace = _workspaces.get(group)
    if workspace is None:
        workspace = kernel.ExpertParallel(
            group.rank_in_group, group.world_size, group.cpu_group, group.device
        )
        workspace.warm_up(weights)
        _workspaces[group] = workspace
    return workspace


def fused_ep_ready_on_all_ranks(local_ready: bool) -> bool:
    """Agree during model loading before entering fused EP setup collectives."""
    ready = torch.tensor(int(local_ready), dtype=torch.int32, device="cpu")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=get_ep_group().cpu_group)
    return bool(ready)


def fused_ep_rows_hint(
    counts: list[int], kernel_capacity: int, runtime_mode: CUDAGraphMode
) -> int | None:
    """Use the DP-wide padded counts to select the captured path on every rank."""
    if runtime_mode != CUDAGraphMode.FULL:
        return None
    max_rows = max(counts)
    # The published MI350X graph measurements cover up to 1,024 rows per rank.
    if not 1 <= max_rows <= min(kernel_capacity, 1024):
        return None
    return -(-sum(counts) // len(counts))
