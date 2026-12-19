# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch


@dataclass(slots=True)
class EplbStats:
    """Load and topology snapshot for one EPLB planning call.

    Policies may accept subclasses with additional planning inputs."""

    global_expert_load_window: torch.Tensor
    """
    Expert load window, converted to CPU before policy invocation.
    Built-in policies use shape (num_moe_layers, num_logical_experts).
    """
    num_replicas: int
    """
    Number of physical experts.
    """
    num_groups: int
    """
    Number of expert groups.
    """
    num_nodes: int
    """
    Number of nodes.
    """
    num_gpus: int
    """
    Number of GPUs.
    """


@dataclass(slots=True)
class PhasedEplbStats(EplbStats):
    """`EplbStats` with the load of the prefill-carrying steps apart."""

    prefill_expert_load_window: torch.Tensor
    """The part of `global_expert_load_window` recorded in steps that scheduled
    prefill tokens on the recording rank; same shape, on CPU."""


@dataclass(frozen=True, slots=True)
class WindowContext:
    """Placement and execution topology for one model at a planning boundary."""

    num_replicas: int
    num_groups: int
    num_nodes: int
    num_gpus: int
    num_logical: int
    tile_m: int | None
    single_nvlink_domain: bool
    is_async: bool
    fault_tolerant: bool
    elastic: bool
    policy_type: type["AbstractEplbPolicy"]
    route_copies: tuple[int, ...] = ()


@dataclass(slots=True)
class WindowPlan:
    """CPU placement and global raw logical counts, including unchanged layers."""

    new_map: torch.Tensor
    logical_load: torch.Tensor


class WindowPlanner(Protocol):
    """Prepare per-step inputs in the parent and delegate the CPU solve."""

    def supports(self, ctx: WindowContext) -> bool: ...

    def plan(
        self,
        window_cpu: torch.Tensor,
        old_map_cpu: torch.Tensor,
        *,
        ctx: WindowContext,
        group: torch.distributed.ProcessGroup,
        solve: Callable[[EplbStats, torch.Tensor], torch.Tensor],
    ) -> WindowPlan | None:
        """Return None on coordinated cancellation, including a failed peer."""
        ...


class AbstractEplbPolicy(ABC):
    window_planner: ClassVar[WindowPlanner | None] = None
    """Optional planner for policies that consume individual physical steps."""

    needs_prefill_load: bool = False
    """Plan from `PhasedEplbStats` (synchronous and async rearrangements)."""
    gates_itself: bool = False
    """The policy returns the old map when moving is not worth it, so no
    platform gate is applied on top."""

    def preserves_single_replica_permutation(self, ctx: WindowContext) -> bool:
        """Whether window plans for this context permute one copy of each expert."""
        return False

    @abstractmethod
    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Entry point for expert-parallelism load balancer.

        Args:
            stats: Load/topology snapshot with a CPU load tensor.
                Built-in policies use `[layers, num_logical_experts]` loads.
                Policy-specific subclasses may provide additional inputs.
            old_global_expert_indices: [layers, num_replicas], the old global
                expert indices. Used to avoid unnecessary weight copying
                for experts moving within one rank.

        Returns:
            physical_to_logical_map: [layers, num_replicas], the expert
                index of each replica, on CPU.

        """
        raise NotImplementedError
