# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-slot, symmetric-board, and workspace layouts for PCLB."""

from dataclasses import dataclass
from typing import Final

PCLB_REPLICA_SLOTS_PER_RANK: Final = 2
PCLB_SUPPORTED_SLOTS_PER_RANK: Final = (1, 2)
BOARD_HEADER_WORDS: Final = 16
EPOCH_MASK: Final = 0x7FFFFFFF


def _check_topology(
    ep_size: int,
    num_experts: int,
    replica_slots_per_rank: int = PCLB_REPLICA_SLOTS_PER_RANK,
) -> None:
    if replica_slots_per_rank not in PCLB_SUPPORTED_SLOTS_PER_RANK:
        raise ValueError(
            "PCLB supports 1 or 2 replica slots per EP rank, got "
            f"{replica_slots_per_rank}."
        )
    if ep_size < 2:
        raise ValueError(f"PCLB needs at least 2 EP ranks, got {ep_size}.")
    if num_experts % ep_size != 0:
        raise ValueError(
            f"PCLB needs the {num_experts} routed experts to divide evenly over "
            f"the {ep_size} EP ranks."
        )
    if num_experts < replica_slots_per_rank * ep_size:
        raise ValueError(
            f"PCLB needs at least {replica_slots_per_rank} routed experts "
            f"per EP rank, got {num_experts} for {ep_size} ranks."
        )


def _infer_ep_size(num_redundant_experts: int) -> int:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.distributed.parallel_state import get_ep_group

    try:
        ep_size = get_ep_group().world_size
    except AssertionError:
        ep_size = 0
    if ep_size < 2:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            pc = vllm_config.parallel_config
            ep_size = (
                pc.tensor_parallel_size
                * pc.prefill_context_parallel_size
                * pc.data_parallel_size
            )
    if ep_size >= 2:
        return ep_size
    if num_redundant_experts % PCLB_REPLICA_SLOTS_PER_RANK != 0:
        raise ValueError(
            f"PCLB needs {PCLB_REPLICA_SLOTS_PER_RANK} redundant experts per EP "
            "rank when the EP size is unknown, got "
            f"num_redundant_experts={num_redundant_experts}."
        )
    return num_redundant_experts // PCLB_REPLICA_SLOTS_PER_RANK


def pclb_initial_physical_to_logical_map(
    num_routed_experts: int,
    num_redundant_experts: int,
    ep_size: int | None = None,
) -> list[int]:
    """Build initial PCLB physical-to-logical map (homes then K replicas per rank)."""
    if ep_size is None:
        ep_size = _infer_ep_size(num_redundant_experts)
    if ep_size < 2:
        raise ValueError(f"PCLB needs at least 2 EP ranks, got {ep_size}.")
    if num_redundant_experts % ep_size != 0:
        raise ValueError(
            "PCLB needs a whole number of redundant experts per EP rank "
            f"(ep_size={ep_size}), got "
            f"num_redundant_experts={num_redundant_experts}."
        )
    replica_slots_per_rank = num_redundant_experts // ep_size
    _check_topology(ep_size, num_routed_experts, replica_slots_per_rank)
    experts_per_rank = num_routed_experts // ep_size
    physical_to_logical: list[int] = []
    for rank in range(ep_size):
        first = rank * experts_per_rank
        physical_to_logical.extend(range(first, first + experts_per_rank))
        physical_to_logical.extend(range(first, first + replica_slots_per_rank))
    return physical_to_logical


@dataclass(frozen=True)
class PclbTopology:
    """Expert-slot topology of a PCLB model."""

    ep_size: int
    num_experts: int
    num_layers: int
    replica_slots_per_rank: int = PCLB_REPLICA_SLOTS_PER_RANK

    def __post_init__(self) -> None:
        _check_topology(self.ep_size, self.num_experts, self.replica_slots_per_rank)
        if self.num_layers < 1:
            raise ValueError(f"PCLB needs a MoE layer, got {self.num_layers}.")

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def physical_slots_per_rank(self) -> int:
        return self.experts_per_rank + self.replica_slots_per_rank

    @property
    def num_physical(self) -> int:
        return self.ep_size * self.physical_slots_per_rank

    @property
    def num_replica_slots(self) -> int:
        return self.ep_size * self.replica_slots_per_rank

    def home_slot(self, expert: int) -> int:
        if not 0 <= expert < self.num_experts:
            raise ValueError(f"Expert {expert} is outside [0, {self.num_experts}).")
        rank, k = divmod(expert, self.experts_per_rank)
        return rank * self.physical_slots_per_rank + k

    def home_slot_map(self) -> list[int]:
        return [self.home_slot(expert) for expert in range(self.num_experts)]

    def initial_replica_residents(self) -> list[int]:
        experts_per_rank = self.experts_per_rank
        return [
            rank * experts_per_rank + k
            for rank in range(self.ep_size)
            for k in range(self.replica_slots_per_rank)
        ]


@dataclass(frozen=True)
class BoardLayout:
    """Int32 word offsets of the symmetric per-rank PCLB board."""

    num_words: int
    dir_offset: int
    dp_hist_offset: int
    dp_epoch_offset: int
    reserved_offset: int
    reserved_words: int


def board_layout(
    num_layers: int,
    num_experts: int,
    replica_slots_per_rank: int = PCLB_REPLICA_SLOTS_PER_RANK,
) -> BoardLayout:
    """Compute board word offsets matching `csrc/moe/pclb`."""
    layer_expert_words = num_layers * num_experts
    reserved_words = 4 * layer_expert_words
    done_offset = BOARD_HEADER_WORDS + reserved_words
    dir_offset = (done_offset + num_layers + 1) & ~1
    dir_words = 2 * num_layers * replica_slots_per_rank * 2
    dp_hist_offset = (dir_offset + dir_words + 3) & ~3
    dp_epoch_offset = dp_hist_offset + 2 * layer_expert_words
    return BoardLayout(
        num_words=dp_epoch_offset + num_layers,
        dir_offset=dir_offset,
        dp_hist_offset=dp_hist_offset,
        dp_epoch_offset=dp_epoch_offset,
        reserved_offset=BOARD_HEADER_WORDS,
        reserved_words=reserved_words,
    )


def router_workspace_numel(num_experts: int, ep_size: int) -> int:
    """Int32 length of the zero-initialized router workspace."""
    return 34 * num_experts + 4 + 64 * ep_size
