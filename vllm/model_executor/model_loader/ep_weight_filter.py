# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filter out non-local expert weights during loading to avoid redundant I/O.

In DP+EP deployments each rank only needs its own expert shard.  Skipping
non-local expert tensors *before* they are read from disk eliminates the
majority of storage I/O for MoE models (experts typically account for
~85-90 % of total weight bytes).
"""

import regex as re

# Matches per-expert weight names like ".experts.42.gate_proj.weight".
# Does NOT match 3D fused-expert names like ".experts.gate_proj.weight"
# (no numeric id) — those are intentionally left unfiltered so the full
# tensor is loaded and sliced later by RoutedExperts.weight_loader.
_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")
# The decoder layer of a weight name (".layers.12.").
_LAYER_ID_RE = re.compile(r"\.layers\.(\d+)\.")
# NVFP4 per-expert global scales (one value per expert).
_GLOBAL_SCALE_SUFFIXES = ("weight_scale_2", "input_scale")


class LayerExpertIds:
    """Local expert ids that differ per decoder layer: `layers[L]` for the expert
    weights of layer `L`, `default` for every other layer.

    A model whose ranks hold a different expert subset per layer (e.g. expert DWDP
    on the SM107 MegaMoE, where each layer keeps half of the EP-local experts)
    returns one from its `restrict_local_expert_ids` hook so the loader skips the
    rest before reading them."""

    skip_expert_scales = False

    def __init__(self, default: set[int], layers: dict[int, set[int]]):
        self.default = default
        self.layers = layers

    def __len__(self) -> int:
        return len(self.default)

    def contains(self, weight_name: str, expert_id: int) -> bool:
        m = _LAYER_ID_RE.search(weight_name)
        ids = self.layers.get(int(m.group(1)), self.default) if m else self.default
        return expert_id in ids


class ExpertIdSet(set):
    """A plain local-expert-id set that also skips non-local expert scales."""

    skip_expert_scales = True


def with_expert_scales_skipped(
    local_expert_ids: "set[int] | LayerExpertIds",
) -> "ExpertIdSet | LayerExpertIds":
    """The same filter, marked so non-local expert scale tensors are skipped too.
    Only for models whose expert weight loader ignores every non-local expert
    tensor (bit-identical loaded weights)."""
    if isinstance(local_expert_ids, LayerExpertIds):
        local_expert_ids.skip_expert_scales = True
        return local_expert_ids
    return ExpertIdSet(local_expert_ids)


def parse_expert_id(weight_name: str) -> int | None:
    """Return the expert id embedded in *weight_name*, or `None` if it is
    not an per-expert weight.

    Returns `None` for dense weights (attention, layernorm, embedding),
    shared experts, and 3D fused-expert tensors where all experts are stored
    in a single tensor without a numeric expert id in the name."""
    m = _EXPERT_ID_RE.search(weight_name)
    return int(m.group(1)) if m else None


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
        base = num_experts // ep_size
        remainder = num_experts % ep_size
        start = ep_rank * base + min(ep_rank, remainder)
        local_count = base + (1 if ep_rank < remainder else 0)
        return set(range(start, start + local_count))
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


def should_skip_weight(
    weight_name: str,
    local_expert_ids: "set[int] | LayerExpertIds | None",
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
    # A model whose expert loader drops every non-local expert tensor marks its
    # filter with `skip_expert_scales` (see ExpertIdSet): then the scales of
    # non-local experts are skipped too (NVFP4 block scales are ~1/8 of the
    # expert bytes).
    if not weight_name.endswith((".weight", ".weight_packed")) and not getattr(
        local_expert_ids, "skip_expert_scales", False
    ):
        return False
    if isinstance(local_expert_ids, LayerExpertIds):
        if weight_name.endswith(_GLOBAL_SCALE_SUFFIXES):
            # Per-expert global scales stay whole under per-layer narrowing (expert
            # DWDP keeps every EP-local expert's alphas, not just the resident
            # half's), so they are filtered by the un-narrowed EP-local set.
            return eid not in local_expert_ids.default
        return not local_expert_ids.contains(weight_name, eid)
    return eid not in local_expert_ids
