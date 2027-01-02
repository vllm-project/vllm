# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filter out non-local expert weights during loading to avoid redundant I/O.

In DP+EP deployments each rank only needs its own expert shard.  Skipping
non-local expert tensors *before* they are read from disk eliminates the
majority of storage I/O for MoE models (experts typically account for
~85-90 % of total weight bytes).
"""

import regex as re
from torch import nn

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


def moe_layer_partitions(model: nn.Module) -> set[tuple[int, str]]:
    """Return the ``(num_logical_experts, placement)`` pairs that the MoE
    layers of *model* split across EP ranks.

    A layer's count can differ from the model config's, as in a draft model
    or experts padded to a multiple of the EP size. Only ``RoutedExperts``
    and ``DeepGemmMegaMoEExperts`` layers are found.
    """
    # Lazy: this module is imported by weight_utils.
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    partitions: set[tuple[int, str]] = set()
    for module in model.modules():
        if isinstance(module, RoutedExperts):
            partitions.add(
                (
                    module.moe_config.num_logical_experts,
                    module.expert_map_manager.placement_strategy,
                )
            )
        elif isinstance(module, DeepGemmMegaMoEExperts):
            partitions.add((module.num_logical_experts, "linear"))
    return partitions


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
    # Only skip heavy weight tensors, never scale/metadata tensors.
    # Scale tensors are tiny and some backends need them from ALL experts
    # (e.g. FlashInfer NVFP4 computes a global max of activation scales).
    if not weight_name.endswith((".weight", ".weight_packed")):
        return False
    return eid not in local_expert_ids
