# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolved settings for predict-and-correct EPLB."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from vllm.config.parallel import PCLBConfig

_MAX_PULL_TASKS: Final = 256


@dataclass(frozen=True)
class PclbSettings:
    """Resolved per-rank PCLB settings."""

    mode: Literal["tp", "dp"]
    ep_rank: int
    active_layers: int
    prefill_min_tokens: int
    planner_block_m: int
    planner_mtile: bool
    planner_whole_expert: bool
    min_move_tokens: int
    swap_cost: int
    swap_cost_floor: int
    router_block_m: int
    router_mtile: bool
    dp_timeout_us: int


def pclb_prefill_min_tokens(data_parallel_size: int) -> int:
    """Smallest per-rank max token count that PCLB balances as a prefill step."""
    return 2048 if data_parallel_size == 1 else 256


def resolve_pclb_settings(
    pclb: "PCLBConfig",
    *,
    ep_size: int,
    ep_rank: int,
    data_parallel_size: int,
    num_layers: int,
    replica_slots_per_rank: int,
) -> PclbSettings:
    """Resolve `EPLBConfig.pclb` into per-rank runtime settings."""
    if not 0 <= ep_rank < ep_size:
        raise ValueError(f"EP rank {ep_rank} is outside [0, {ep_size}).")
    if num_layers < 1:
        raise ValueError("PCLB needs a model with MoE layers.")
    active_layers = min(pclb.max_balanced_layers or num_layers, num_layers)
    if replica_slots_per_rank * active_layers > _MAX_PULL_TASKS:
        raise ValueError(
            f"PCLB balances at most {_MAX_PULL_TASKS // replica_slots_per_rank} "
            f"MoE layers with {replica_slots_per_rank} replica slot(s) per EP rank, "
            f"got {active_layers}; set eplb_config.pclb.max_balanced_layers."
        )
    tp = data_parallel_size == 1
    min_move_tokens = (
        pclb.min_move_tokens
        if pclb.min_move_tokens is not None
        else (128 if tp else 32)
    )
    swap_cost = pclb.swap_cost if pclb.swap_cost is not None else (320 if tp else 48)
    swap_cost_floor = (
        pclb.swap_cost_floor
        if pclb.swap_cost_floor is not None
        else (128 if tp else 24)
    )
    return PclbSettings(
        mode="tp" if tp else "dp",
        ep_rank=ep_rank,
        active_layers=active_layers,
        prefill_min_tokens=pclb_prefill_min_tokens(data_parallel_size),
        planner_block_m=128 if tp else 16,
        planner_mtile=tp,
        planner_whole_expert=tp,
        min_move_tokens=min_move_tokens,
        swap_cost=swap_cost,
        swap_cost_floor=swap_cost_floor,
        router_block_m=128 if tp else 16,
        router_mtile=tp,
        dp_timeout_us=500_000,
    )
