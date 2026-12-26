# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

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
    # [Kimi K3] begin pf lane: EPLB sticky
    # placement. Resolved by EplbState in the inference process
    # (policy/sticky.py k31_resolve_policy_call), because async planning runs the
    # policy in a child process that must not keep its own call count.
    k31_policy_call: int | None = field(default=None, kw_only=True)
    """
    1-based policy call index (VLLM_EPLB_STICKY_AFTER count), or None when the
    sticky knobs are not resolved (stock placement).
    """
    k31_sticky: str = field(default="", kw_only=True)
    """
    Sticky move budget for this call ("" = default re-pack).
    """
    k31_keep: bool = field(default=False, kw_only=True)
    """
    Keep the current placement (K31_EPLB_MIN_TOKENS: near-empty load window).
    """
    # [Kimi K3] end pf lane


@dataclass(slots=True)
class PhasedEplbStats(EplbStats):
    """`EplbStats` with the load of the prefill-carrying steps apart."""

    prefill_expert_load_window: torch.Tensor
    """The part of `global_expert_load_window` recorded in steps that scheduled
    prefill tokens on the recording rank; same shape, on CPU."""


class AbstractEplbPolicy(ABC):
    needs_prefill_load: bool = False
    """Plan from `PhasedEplbStats` (synchronous and async rearrangements)."""
    gates_itself: bool = False
    """The policy returns the old map when moving is not worth it, so no
    platform gate is applied on top."""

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
