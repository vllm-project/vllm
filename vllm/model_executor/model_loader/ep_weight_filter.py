# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filter out non-local expert weights during loading to avoid redundant I/O.

In DP+EP deployments each rank only needs its own expert shard.  Skipping
non-local expert tensors *before* they are read from disk eliminates the
majority of storage I/O for MoE models (experts typically account for
~85-90 % of total weight bytes).
"""

from collections.abc import Iterable

import regex as re
import torch

# Matches per-expert weight names like ".experts.42.gate_proj.weight".
# Does NOT match 3D fused-expert names like ".experts.gate_proj.weight"
# (no numeric id) — those are intentionally left unfiltered so the full
# tensor is loaded and sliced later by RoutedExperts.weight_loader.
_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")


def parse_expert_id(weight_name: str) -> int | None:
    """Return the expert id embedded in *weight_name*, or `None` if it is
    not an per-expert weight.

    Returns `None` for dense weights (attention, layernorm, embedding),
    shared experts, and 3D fused-expert tensors where all experts are stored
    in a single tensor without a numeric expert id in the name."""
    m = _EXPERT_ID_RE.search(weight_name)
    return int(m.group(1)) if m else None


def get_linear_expert_range(num_experts: int, ep_size: int, ep_rank: int) -> range:
    base, remainder = divmod(num_experts, ep_size)
    start = ep_rank * base + min(ep_rank, remainder)
    return range(start, start + base + (ep_rank < remainder))


def compute_local_expert_ids(
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    placement: str = "linear",
) -> set[int] | None:
    """Compute the set of global expert ids owned by *ep_rank*.

    Returns `None` when EP is not active (`ep_size <= 1`), meaning all
    experts are local and no filtering should be performed.

    The distribution logic mirrors
    `vllm.model_executor.layers.fused_moe.layer.determine_expert_map`.

    Args:
        num_experts: Total number of experts in the layer.
        ep_size: Expert parallel world size.
        ep_rank: Rank whose local expert ids are computed.
        placement: `"linear"` for contiguous assignment,
            `"round_robin"` for interleaved assignment.

    """
    if ep_size <= 1:
        return None

    if placement == "linear":
        return set(get_linear_expert_range(num_experts, ep_size, ep_rank))
    elif placement == "round_robin":
        return set(range(ep_rank, num_experts, ep_size))
    else:
        raise ValueError(f"Unknown expert placement strategy: {placement}")


def local_expert_ids_from_expert_maps(
    expert_maps: Iterable[torch.Tensor | None], num_experts: int
) -> set[int] | None:
    """Return the global expert ids that the MoE layers' expert maps keep on
    this rank, or `None` when EP is not active (no maps).

    The maps are the layers' own (`ExpertMapManager.expert_map`), so the ids
    follow the placement the layers actually use, which can differ from the
    requested `expert_placement_strategy` (round_robin falls back to linear).
    Entries past `num_experts` (fused shared experts) are ignored.

    Raises:
        ValueError: if the layers keep different experts.

    """
    local_ids = {
        None
        if expert_map is None
        else frozenset(torch.nonzero(expert_map[:num_experts] >= 0).flatten().tolist())
        for expert_map in expert_maps
    }
    if len(local_ids) != 1:
        raise ValueError("MoE layers keep different experts on this rank")
    (ids,) = local_ids
    return None if ids is None else set(ids)


def compute_eplb_local_expert_ids(
    num_experts: int,
    num_redundant_experts: int,
    ep_size: int,
    ep_rank: int,
) -> set[int] | None:
    """Compute the logical expert ids *ep_rank* must load when EPLB is on.

    EPLB splits `num_experts + num_redundant_experts` physical slots
    linearly across ranks and fills each from the initial physical-to-logical
    map, so redundant slots can need experts from other ranks' shards.
    Rebalancing later moves weights GPU-to-GPU, so loading only has to
    satisfy the initial map.

    Returns `None` when EP is not active (`ep_size <= 1`).
    """
    # Lazy: this module is imported by weight_utils. The map comes from
    # EplbState so the filter and the weight loader always agree.
    from vllm.distributed.eplb.eplb_state import EplbState

    local_physical = compute_local_expert_ids(
        num_experts + num_redundant_experts,
        ep_size,
        ep_rank,
        placement="linear",
    )
    if local_physical is None:
        return None
    initial_map = EplbState.build_initial_global_physical_to_logical_map(
        num_experts, num_redundant_experts
    )
    return {initial_map[p] for p in local_physical}


def should_skip_weight(
    weight_name: str,
    local_expert_ids: set[int] | None,
) -> bool:
    """Return `True` if *weight_name* is an expert weight that does not
    belong to the local rank and should be skipped during loading."""
    if local_expert_ids is None:
        return False
    eid = parse_expert_id(weight_name)
    if eid is None:
        # Not an expert weight (dense / shared-expert / embedding) → keep.
        return False
    # Skip weights and their block scales; keep scalars like input_scale,
    # which some backends reduce over all experts (e.g. FlashInfer NVFP4).
    if not weight_name.endswith(
        (".weight", ".weight_packed", ".weight_scale", ".weight_scale_inv", ".scale")
    ):
        return False
    return eid not in local_expert_ids
