# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-slot, board and workspace layouts of predict-and-correct EPLB.

EP rank ``r`` of ``R`` holds its ``EH = E / R`` home experts followed by ``K``
replica slots, where ``K`` is 1 or 2 (``PCLB_REPLICA_SLOTS_PER_RANK`` = 2 by
default). With ``LP = EH + K`` physical slots per rank, physical expert
``r * LP + k`` is the home slot of expert ``r * EH + k`` for ``k < EH`` and
replica slot ``j = k - EH`` of rank ``r`` otherwise, which is replica
``q = K * r + j`` across ranks.

The offsets here must match the kernels in ``csrc/moe/pclb``.
"""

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
    """Return the EP size the PCLB layout is built for.

    Taken from the EP group when it exists, else from the current vLLM config.
    Without either (e.g. in unit tests) the default of
    ``PCLB_REPLICA_SLOTS_PER_RANK`` replica slots per rank is assumed; pass
    ``ep_size`` to ``pclb_initial_physical_to_logical_map`` to build a
    one-slot layout there.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.distributed.parallel_state import get_ep_group

    try:
        ep_size = get_ep_group().world_size
    except AssertionError:  # The EP group is not initialized.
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
    """Build the initial physical-to-logical expert map of PCLB.

    Each EP rank holds its home experts in order, followed by copies of its
    first ``K = num_redundant_experts // ep_size`` (1 or 2) home experts. A
    replica of an expert homed on the same rank is idle, so the model starts
    out routing exactly like static EP.

    Args:
        num_routed_experts: Number of logical routed experts.
        num_redundant_experts: Number of redundant experts, 1 or 2 per EP rank.
        ep_size: EP size; inferred from the EP group or the current vLLM
            config when omitted.

    Returns:
        The logical expert of each of the
        ``num_routed_experts + num_redundant_experts`` physical experts.

    Raises:
        ValueError: If the expert counts do not fit the PCLB layout.

    """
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
    """Expert-slot topology of a PCLB model.

    Attributes:
        ep_size: Number of EP ranks (R).
        num_experts: Number of logical routed experts (E).
        num_layers: Number of MoE layers (NL).
        replica_slots_per_rank: Replica slots per EP rank (K), 1 or 2.

    """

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
        """Home experts per EP rank (EH)."""
        return self.num_experts // self.ep_size

    @property
    def physical_slots_per_rank(self) -> int:
        """Physical expert slots per EP rank (LP), home slots first."""
        return self.experts_per_rank + self.replica_slots_per_rank

    @property
    def num_physical(self) -> int:
        """Physical experts over all EP ranks (P)."""
        return self.ep_size * self.physical_slots_per_rank

    @property
    def num_replica_slots(self) -> int:
        """Replica slots over all EP ranks."""
        return self.ep_size * self.replica_slots_per_rank

    def home_slot(self, expert: int) -> int:
        """Return the physical index of the home slot of ``expert``."""
        if not 0 <= expert < self.num_experts:
            raise ValueError(f"Expert {expert} is outside [0, {self.num_experts}).")
        rank, k = divmod(expert, self.experts_per_rank)
        return rank * self.physical_slots_per_rank + k

    def home_slot_map(self) -> list[int]:
        """Return the home slot of every logical expert (the ``home_map``)."""
        return [self.home_slot(expert) for expert in range(self.num_experts)]

    def logical_expert_map(self, rank: int) -> list[int]:
        """Return the expert map of ``rank`` indexed by logical expert id.

        Entry ``e`` is the local index on ``rank`` of the home slot of expert
        ``e`` if ``rank`` homes it, and -1 otherwise: the physical expert map
        composed with ``home_slot_map``. It has the ``P`` entries of the
        physical map; those from ``E`` on are -1.

        Args:
            rank: EP rank.

        Raises:
            ValueError: If ``rank`` is not an EP rank.

        """
        if not 0 <= rank < self.ep_size:
            raise ValueError(f"EP rank {rank} is outside [0, {self.ep_size}).")
        experts_per_rank = self.experts_per_rank
        expert_map = [-1] * self.num_physical
        first = rank * experts_per_rank
        expert_map[first : first + experts_per_rank] = range(experts_per_rank)
        return expert_map

    def initial_replica_residents(self) -> list[int]:
        """Return the initial expert of each replica slot (a ``cur_all`` row).

        Rank ``r`` starts with copies of its first ``replica_slots_per_rank``
        home experts, matching ``pclb_initial_physical_to_logical_map``.
        """
        experts_per_rank = self.experts_per_rank
        return [
            rank * experts_per_rank + k
            for rank in range(self.ep_size)
            for k in range(self.replica_slots_per_rank)
        ]


@dataclass(frozen=True)
class BoardLayout:
    """Offsets, in int32 words, of the symmetric per-rank PCLB board.

    The board holds a header, a reserved region that the kernels' offsets
    skip, per-layer done flags, the published replica directory and the
    histograms exchanged by the data-parallel router.

    Attributes:
        num_words: Size of the board.
        dir_offset: Start of the int64 ``[2, num_layers, K]`` directory of
            replica residents, each tagged with its epoch in the high word.
        dp_hist_offset: Start of the double-buffered int32
            ``[2, num_layers, num_experts]`` data-parallel histograms.
        dp_epoch_offset: Start of the int32 ``[num_layers]`` epochs that
            publish those histograms.
        reserved_offset: Start of the reserved region, which nothing reads or
            writes.
        reserved_words: Its size; the kernels place the done flags after it.

    """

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
    """Lay out the symmetric PCLB board.

    Args:
        num_layers: Number of MoE layers.
        num_experts: Number of logical routed experts.
        replica_slots_per_rank: Replica slots per EP rank (1 or 2).

    Returns:
        The board layout shared by the planner and the routers.

    """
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
    """Return the int32 size of the zero-initialized router workspace.

    The workspace holds the per-step split table (``num_experts``), the
    histogram scratch (``num_experts``), a 4-word barrier, the per-CTA
    histograms (``32 * num_experts``) and the per-CTA quotas
    (``32 * 2 * ep_size``, sized for the maximum of two replica slots per
    rank).
    """
    return 34 * num_experts + 4 + 64 * ep_size
