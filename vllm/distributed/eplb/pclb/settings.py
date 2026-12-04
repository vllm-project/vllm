# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolved settings for predict-and-correct EPLB."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from vllm.distributed.eplb.pclb.layout import PCLB_REPLICA_SLOTS_PER_RANK

if TYPE_CHECKING:
    from vllm.config.parallel import PCLBConfig

_EP_SIZE: Final = 8
_MAX_PULL_TASKS: Final = 256


@dataclass(frozen=True)
class PclbSettings:
    """Resolved per-rank PCLB settings."""

    mode: Literal["tp", "dp"]
    ep_size: int
    ep_rank: int
    num_layers: int
    active_layers: int
    prefill_min_tokens: int
    planner_block_m: int
    planner_mtile: bool
    planner_whole_expert: bool
    min_move_tokens: int
    swap_cost: int
    swap_cost_floor: int
    forecast_decay: float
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
    replica_slots_per_rank: int = PCLB_REPLICA_SLOTS_PER_RANK,
) -> PclbSettings:
    """Resolve `EPLBConfig.pclb` into per-rank runtime settings."""
    if ep_size != _EP_SIZE:
        raise ValueError(
            f"The PCLB kernels are built for {_EP_SIZE} EP ranks, got "
            f"ep_size={ep_size}."
        )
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
    swap_cost = pclb.swap_cost
    if swap_cost is None:
        swap_cost = 320 if tp else 256
    forecast_decay = pclb.forecast_decay
    if forecast_decay is None:
        forecast_decay = 0.88 if tp else 0.80
    return PclbSettings(
        mode="tp" if tp else "dp",
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_layers=num_layers,
        active_layers=active_layers,
        prefill_min_tokens=pclb_prefill_min_tokens(data_parallel_size),
        planner_block_m=128 if tp else 16,
        planner_mtile=tp,
        planner_whole_expert=tp,
        min_move_tokens=pclb.min_move_tokens,
        swap_cost=swap_cost,
        swap_cost_floor=pclb.swap_cost_floor,
        forecast_decay=forecast_decay,
        router_block_m=128 if tp else 16,
        router_mtile=tp,
        dp_timeout_us=200_000,
    )
