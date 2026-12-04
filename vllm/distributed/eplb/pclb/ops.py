# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python wrappers for PCLB ops in `torch.ops._moe_C`."""

import torch

from vllm.platforms import current_platform


def pclb_ops_available() -> bool:
    """Return whether the PCLB ops are registered."""
    current_platform.import_kernels()
    return hasattr(torch.ops._moe_C, "pclb_route_tp")


def pclb_supported(ep_size: int, num_experts: int) -> bool:
    """Return whether the kernels are built for `(ep_size, num_experts)`."""
    return torch.ops._moe_C.pclb_supported.default(ep_size, num_experts)


def route_home(topk_ids: torch.Tensor, home_map: torch.Tensor) -> None:
    """Map every token in `topk_ids` to its expert's home physical slot (graph-safe)."""
    torch.ops._moe_C.pclb_route_home.default(topk_ids, home_map)


def route_tp(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    cnt_row: torch.Tensor,
    workspace: torch.Tensor,
    block_m: int,
    mtile: bool,
) -> None:
    """Balance one layer over its replicas for tensor-parallel EP."""
    torch.ops._moe_C.pclb_route_tp.default(
        topk_ids, cur_all_row, cnt_row, workspace, block_m, mtile
    )


def route_dp(
    topk_ids: torch.Tensor,
    board_ptrs: torch.Tensor,
    cnt_row: torch.Tensor,
    workspace: torch.Tensor,
    rank: int,
    layer: int,
    num_layers: int,
    board_epoch: int,
    dir_epoch: int,
    block_m: int,
    min_quota: int,
    timeout_us: int,
) -> None:
    """Balance one layer over its replicas for data-parallel EP."""
    torch.ops._moe_C.pclb_route_dp.default(
        topk_ids,
        board_ptrs,
        cnt_row,
        workspace,
        rank,
        layer,
        num_layers,
        board_epoch,
        dir_epoch,
        block_m,
        min_quota,
        timeout_us,
    )


def plan_and_pull(
    cnt: torch.Tensor,
    ema: torch.Tensor,
    own_cur: torch.Tensor,
    cur_all: torch.Tensor,
    plan: torch.Tensor,
    stats: torch.Tensor,
    scratch: torch.Tensor,
    own_dir: torch.Tensor | None,
    mirror_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    slot_nbytes: torch.Tensor,
    rank: int,
    active_layers: int,
    next_dir_epoch: int,
    block_m: int,
    mtile: bool,
    whole_expert: bool,
    min_quota: int,
    swap_cost: int,
    swap_cost_floor: int,
    ema_decay: float,
) -> None:
    """Plan next-step replicas and pull newly placed expert weights over NVLink."""
    torch.ops._moe_C.pclb_plan_and_pull.default(
        cnt,
        ema,
        own_cur,
        cur_all,
        plan,
        stats,
        scratch,
        own_dir,
        mirror_ptrs,
        dst_ptrs,
        slot_nbytes,
        rank,
        active_layers,
        next_dir_epoch,
        block_m,
        mtile,
        whole_expert,
        min_quota,
        swap_cost,
        swap_cost_floor,
        ema_decay,
    )
