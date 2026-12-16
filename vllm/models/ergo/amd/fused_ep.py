# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from vllm.config import CUDAGraphMode
from vllm.distributed import GroupCoordinator, get_ep_group
from vllm.model_executor.amd_kernels_routes import dp_max_tokens

from .ops.moe import ROUTES

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

# The decode graph sizes measured on MI350X, as in DeepSeek-V4.1's fused EP.
MAX_ROWS = 1024
_workspaces: WeakKeyDictionary[GroupCoordinator, Any] = WeakKeyDictionary()


@dataclass
class FusedEP:
    workspace: Any
    weights: Any
    norm_scale: torch.Tensor


def prepare_fused_ep(
    layer: "RoutedExperts",
    quant: "FusedMoEQuantConfig | None",
    previous: FusedEP | None,
) -> FusedEP:
    """Share one workspace across layers, before graph capture."""
    group = get_ep_group()
    moe = layer.moe_config
    workspace = _workspaces.get(group)
    layout = dict(
        rank=group.rank_in_group,
        world=group.world_size,
        group=group.cpu_group,
        device=group.device,
        hidden=moe.hidden_dim,
        inter=moe.intermediate_size_per_partition,
        top_k=moe.experts_per_token,
        experts_per_rank=moe.num_local_experts,
        max_tokens=MAX_ROWS,
    )
    weights = None
    reason = None
    try:
        from amd_kernels.moe import (
            prepare_relu2_norm_expert_weights,
            relu2_norm_expert_parallel,
            relu2_norm_expert_parallel_blocker,
        )
    except ImportError as exc:
        reason = str(exc)
    else:
        if not ROUTES.on("ergo_fused_ep8"):
            reason = "requires the ergo_fused_ep8 route enabled on gfx950"
        elif quant is None or quant.w1_scale is None or quant.w2_scale is None:
            reason = "requires AITER MXFP4 weights and scales"
        else:
            # amd-kernels returns the reason it cannot serve the layer.
            prepared = prepare_relu2_norm_expert_weights(
                layer.w13_weight,
                quant.w1_scale,
                layer.w2_weight,
                quant.w2_scale,
                moe.experts_per_token,
                shuffled=True,
            )
            if isinstance(prepared, str):
                reason = prepared
            else:
                weights = prepared
        if reason is None and workspace is None:
            reason = relu2_norm_expert_parallel_blocker(**layout)

    # All ranks must agree before the workspace and scale collectives.
    ready = torch.tensor(int(reason is None), device="cpu")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not ready:
        reason = reason or "unavailable on a peer"
        raise RuntimeError(f"Cannot prepare Ergo MXFP8 fused EP: {reason}")

    if workspace is None:
        workspace = relu2_norm_expert_parallel(**layout)
        workspace.warm_up(weights)
        _workspaces[group] = workspace
    norm_scale = group.all_gather(
        layer.expert_output_norm_scale.detach().contiguous(), dim=0
    )
    if previous is not None:
        # Captured graphs retain the original scale buffer across weight reloads.
        previous.norm_scale.copy_(norm_scale)
        norm_scale = previous.norm_scale
    return FusedEP(workspace, weights, norm_scale)


def fused_ep_rows_hint(num_tokens: int, runtime_mode: CUDAGraphMode) -> int | None:
    """Decide on the DP group's largest row count so every rank takes the same
    path; fused EP serves full decode graphs of up to `MAX_ROWS` rows."""
    if runtime_mode != CUDAGraphMode.FULL:
        return None
    rows = dp_max_tokens(num_tokens)
    return rows if 1 <= rows <= MAX_ROWS else None
