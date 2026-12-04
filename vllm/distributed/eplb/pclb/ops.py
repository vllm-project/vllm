# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wrappers of the PCLB ops in ``torch.ops._moe_C``.

The ops launch on the current CUDA stream and update their mutable tensor
arguments in place. ``route_tp``, ``route_dp``, ``plan_and_pull`` and
``plan_and_pull_decode`` raise while the stream is being captured into a CUDA
graph; ``route_home`` and ``route_tp_decode`` are graph-safe. ``topk_ids`` is a
contiguous int32 or int64 ``[num_tokens, top_k]`` tensor of logical expert ids,
rewritten to physical ids; ids outside ``[0, num_experts)`` pass through
unchanged. ``split_row`` and ``cnt_row`` are int32 rows over the ``P``
physical experts.
"""

import torch

from vllm.platforms import current_platform


def pclb_ops_available() -> bool:
    """Return whether the PCLB ops are registered.

    They are built for the SM100 family with CUDA 12.9 or newer.
    """
    current_platform.import_kernels()
    return hasattr(torch.ops._moe_C, "pclb_route_tp")


def pclb_supported(ep_size: int, num_experts: int) -> bool:
    """Return whether the kernels are built for this topology.

    Args:
        ep_size: Number of EP ranks.
        num_experts: Number of logical routed experts.

    """
    return torch.ops._moe_C.pclb_supported.default(ep_size, num_experts)


def route_home(topk_ids: torch.Tensor, home_map: torch.Tensor) -> None:
    """Route every token to the home slot of its expert.

    Args:
        topk_ids: Expert ids, rewritten in place.
        home_map: int32 ``[num_experts]`` home slot of each expert.

    """
    torch.ops._moe_C.pclb_route_home.default(topk_ids, home_map)


def route_tp_decode(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    cnt_row: torch.Tensor,
    active_weight: int,
) -> None:
    """Route one tensor-parallel decode layer, moving whole experts only.

    Every rank sees the same batch and reaches the same routing. A resident
    replica takes all tokens of its expert when that relieves the more loaded
    of the two ranks; an active expert costs its tokens plus ``active_weight``.

    Args:
        topk_ids: Expert ids, rewritten in place.
        cur_all_row: int32 ``[K * ep_size]`` experts in all replicas, with
            ``K`` (1 or 2) replica slots per rank.
        cnt_row: Token counts per home slot, accumulated in place.
        active_weight: Token-equivalent cost of reading an expert's weights.

    """
    torch.ops._moe_C.pclb_route_tp_decode.default(
        topk_ids, cur_all_row, cnt_row, active_weight
    )


def route_tp(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    cnt_row: torch.Tensor,
    workspace: torch.Tensor,
    block_m: int,
    mtile: bool,
) -> None:
    """Balance one layer over its replicas with tensor-parallel EP.

    Every rank sees the same tokens and computes the same deterministic split.

    Args:
        topk_ids: Expert ids, rewritten in place.
        cur_all_row: int32 ``[K * ep_size]`` expert in each replica slot, with
            ``K`` (1 or 2) replica slots per rank.
        cnt_row: Token counts per home slot, accumulated in place.
        workspace: Zero-initialized router workspace, restored to zero.
        block_m: Token granularity of the moves.
        mtile: Count loads in ``block_m`` tiles.

    """
    torch.ops._moe_C.pclb_route_tp.default(
        topk_ids, cur_all_row, cnt_row, workspace, block_m, mtile
    )


def route_dp(
    topk_ids: torch.Tensor,
    board_ptrs: torch.Tensor,
    split_row: torch.Tensor,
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
    """Balance one layer over its replicas with data-parallel EP.

    Exchanges the layer's expert histogram with the peers over the symmetric
    boards and moves exact per-rank token quotas. If a peer does not publish
    within ``timeout_us``, the layer routes home.

    Args:
        topk_ids: Expert ids, rewritten in place.
        board_ptrs: int64 ``[ep_size]`` board base address of every rank.
        split_row: Split table of the layer, rewritten; nothing reads it.
        cnt_row: Global token counts per home slot, overwritten.
        workspace: Zero-initialized router workspace, restored to zero.
        rank: EP rank of this process.
        layer: Index of the layer.
        num_layers: Number of MoE layers.
        board_epoch: Epoch that tags this step's histograms.
        dir_epoch: Epoch of the replica directory to route by.
        block_m: Token granularity of the moves.
        min_quota: Smallest move, in tokens.
        timeout_us: Peer wait limit, in microseconds.

    """
    torch.ops._moe_C.pclb_route_dp.default(
        topk_ids,
        board_ptrs,
        split_row,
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
    """Plan the next step's replicas and pull the weights of new ones.

    Folds each active layer's histogram into its forecast, re-places replicas
    to relieve the most loaded rank, then copies the new experts' weights from
    their owners into this rank's replica slots.

    Args:
        cnt: int32 ``[num_layers, P]`` token counts per home slot, zeroed.
        ema: float32 ``[num_layers, num_experts]`` histogram forecasts.
        own_cur: int32 ``[num_layers, K]`` experts in this rank's ``K`` (1 or
            2) replicas.
        cur_all: int32 ``[num_layers, K * ep_size]`` experts in all replicas.
        plan: int32 ``[num_layers, 8]`` pull plan of the step.
        stats: int32 ``[8]`` planner counters.
        scratch: int32 ``[num_layers]`` scratch.
        own_dir: int64 ``[2, num_layers, K]`` published replica directory on
            this rank's board, or None.
        mirror_ptrs: int64 ``[num_layers, ep_size, T]`` peer weight addresses.
        dst_ptrs: int64 ``[num_layers, K, T]`` local replica weight addresses.
        slot_nbytes: int64 ``[T]`` bytes per expert of each weight tensor.
        rank: EP rank of this process.
        active_layers: Number of leading layers to balance.
        next_dir_epoch: Epoch stamped on this rank's directory entries.
        block_m: Token granularity of the load model.
        mtile: Count loads in ``block_m`` tiles.
        whole_expert: Also model moving whole experts.
        min_quota: Smallest move, in tokens.
        swap_cost: Token-equivalent cost of pulling one expert.
        swap_cost_floor: Lower bound of the swap cost.
        ema_decay: Base decay of the forecast.

    """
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


def plan_and_pull_decode(
    cnt: torch.Tensor,
    ema: torch.Tensor,
    own_cur: torch.Tensor,
    cur_all: torch.Tensor,
    split: torch.Tensor,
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
    min_quota: int,
    swap_cost: int,
    swap_cost_floor: int,
    ema_decay: float,
    active_weight: float,
    window_steps: int,
) -> None:
    """Re-plan replicas from the last decode window and pull new weights.

    Like :func:`plan_and_pull`, but it moves whole experts only, adds the
    weight-read cost of each active expert and writes the decode split table.
    Tensor-parallel EP only: every rank plans from the same window counts.

    Args:
        cnt: int32 ``[num_layers, P]`` window counts per home slot, zeroed.
        ema: float32 ``[num_layers, num_experts]`` forecasts across windows.
        own_cur: int32 ``[num_layers, K]`` experts in this rank's ``K`` (1 or
            2) replicas.
        cur_all: int32 ``[num_layers, K * ep_size]`` experts in all replicas.
        split: int32 ``[num_layers, P]`` decode split table, overwritten for
            the planned layers.
        plan: int32 ``[num_layers, 8]`` pull plan.
        stats: int32 ``[8]`` planner counters.
        scratch: int32 ``[num_layers]`` scratch.
        own_dir: int64 ``[2, num_layers, K]`` published replica directory on
            this rank's board, or None.
        mirror_ptrs: int64 ``[num_layers, ep_size, T]`` peer weight addresses.
        dst_ptrs: int64 ``[num_layers, K, T]`` local replica weight addresses.
        slot_nbytes: int64 ``[T]`` bytes per expert of each weight tensor.
        rank: EP rank of this process.
        active_layers: Number of leading layers to balance.
        next_dir_epoch: Epoch stamped on this rank's directory entries.
        min_quota: Smallest move, in window tokens.
        swap_cost: Token-equivalent cost of pulling one expert.
        swap_cost_floor: Lower bound of the swap cost.
        ema_decay: Base decay of the forecast across windows.
        active_weight: Token-equivalent weight-read cost per active expert and
            step; 0 balances tokens only.
        window_steps: Decode steps in the window.

    """
    torch.ops._moe_C.pclb_plan_and_pull_decode.default(
        cnt,
        ema,
        own_cur,
        cur_all,
        split,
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
        min_quota,
        swap_cost,
        swap_cost_floor,
        ema_decay,
        active_weight,
        window_steps,
    )
