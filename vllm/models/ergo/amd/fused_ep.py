# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from vllm.distributed import GroupCoordinator, get_ep_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import (  # noqa: E501
        ExpertParallel,
        ExpertWeights,
    )

    from .moe import ErgoMoE


@cache
def amd_kernels_fused_ep() -> ModuleType:
    try:
        return import_module(
            "amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8"
        )
    except ImportError as exc:
        raise ValueError(
            "VLLM_ROCM_ERGO_FUSED_EP=1 requires amd-kernels with Ergo fused EP."
        ) from exc


_workspaces: WeakKeyDictionary[GroupCoordinator, "ExpertParallel"] = WeakKeyDictionary()


def get_fused_ep_workspace(weights: "ExpertWeights") -> "ExpertParallel":
    """Create and warm up a workspace collectively before graph capture."""
    group = get_ep_group()
    workspace = _workspaces.get(group)
    if workspace is None:
        workspace = amd_kernels_fused_ep().ExpertParallel(
            group.rank_in_group, group.world_size, group.cpu_group, group.device
        )
        workspace.warm_up(weights)
        _workspaces[group] = workspace
    return workspace


def _ergo_fused_ep_moe(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer: ErgoMoE = get_forward_context().no_compile_layers[layer_name]
    return layer.fused_ep_forward(hidden_states, router_logits)


def _ergo_fused_ep_moe_fake(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states, memory_format=torch.contiguous_format)


direct_register_custom_op(
    op_name="ergo_fused_ep_moe",
    op_func=_ergo_fused_ep_moe,
    fake_impl=_ergo_fused_ep_moe_fake,
)
