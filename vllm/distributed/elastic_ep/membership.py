# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Membership math and validation for Elastic EP stable rank slots."""

from collections.abc import Sequence
from typing import Any


def validate_removed_dp_ranks_input(removed_dp_ranks: Any) -> list[int] | None:
    """Validate and normalize an optional `removed_dp_ranks` argument.

    Returns a sorted list of unique non-negative integer rank IDs, or `None`
    if not provided.
    """
    if removed_dp_ranks is None:
        return None
    if not isinstance(removed_dp_ranks, list):
        raise ValueError("removed_dp_ranks must be a list of non-negative integers")
    normalized: list[int] = []
    seen: set[int] = set()
    for rank in removed_dp_ranks:
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("removed_dp_ranks must contain non-negative integers only")
        if rank in seen:
            raise ValueError(f"removed_dp_ranks contains duplicate rank {rank}")
        seen.add(rank)
        normalized.append(rank)
    normalized.sort()
    return normalized


def is_contiguous_prefix(active_dp_ranks: Sequence[int]) -> bool:
    """Return True if `active_dp_ranks` is `[0, 1, ..., len - 1]`."""
    return list(active_dp_ranks) == list(range(len(active_dp_ranks)))


def get_active_dp_ranks(parallel_config: Any, dp_size: int | None = None) -> list[int]:
    """Return sorted active DP slots from `parallel_config` (or contiguous default)."""
    active = getattr(parallel_config, "_active_dp_ranks", None)
    if active is not None:
        return list(active)
    size = dp_size if dp_size is not None else parallel_config.data_parallel_size
    return list(range(size))


def check_sparse_backend_support(
    all2all_backend: str | None, active_dp_ranks: Sequence[int]
) -> None:
    """Fail closed for backends that do not yet support sparse EP slots.

    `nixl_ep` and `mooncake_ep` currently track contiguous rank prefixes
    (`connected_ep_size` / `active_ep_size`) and contiguous EPLB slot slices;
    tail scale-down remains supported, while non-contiguous sparse topologies
    are tracked for Milestone 2 of #72906.
    """
    if all2all_backend in ("nixl_ep", "mooncake_ep") and not is_contiguous_prefix(
        active_dp_ranks
    ):
        raise NotImplementedError(
            f"Sparse non-contiguous DP rank membership {list(active_dp_ranks)} "
            f"is not yet supported with all2all_backend='{all2all_backend}'."
        )


def resolve_elastic_ep_membership(
    cur_active_dp_ranks: Sequence[int],
    new_dp_size: int,
    max_dp_size: int,
    removed_dp_ranks: Sequence[int] | None = None,
    *,
    leader_dp_rank: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Compute target Elastic EP rank membership while keeping surviving IDs stable.

    Args:
        cur_active_dp_ranks: Currently active DP rank slot IDs.
        new_dp_size: Target number of active DP ranks.
        max_dp_size: Configured maximum DP size (`--elastic-ep-max-dp-size`).
        removed_dp_ranks: Optional explicit active ranks to remove on scale-down.
            When omitted on scale-down, the highest active ranks are removed.
        leader_dp_rank: DP rank currently owning the DP coordinator / rendezvous.

    Returns:
        `(new_active_dp_ranks, added_dp_ranks, resolved_removed_dp_ranks)`,
        each sorted in ascending order.

    """
    cur_active = sorted(cur_active_dp_ranks)
    if not cur_active or len(set(cur_active)) != len(cur_active):
        raise ValueError(
            f"Current active DP ranks must be non-empty and unique, got "
            f"{list(cur_active_dp_ranks)}."
        )
    cur_dp_size = len(cur_active)

    if new_dp_size <= 0:
        raise ValueError(f"new_data_parallel_size must be positive, got {new_dp_size}.")
    if new_dp_size > max_dp_size:
        raise ValueError(
            f"Cannot scale to data_parallel_size {new_dp_size}; "
            f"--elastic-ep-max-dp-size is {max_dp_size}."
        )

    normalized_removed = (
        validate_removed_dp_ranks_input(list(removed_dp_ranks))
        if removed_dp_ranks is not None
        else None
    )

    if new_dp_size == cur_dp_size:
        if normalized_removed is not None:
            raise ValueError(
                "removed_dp_ranks is only valid when scaling down "
                f"(current dp_size={cur_dp_size}, target={new_dp_size})."
            )
        return cur_active, [], []

    if new_dp_size > cur_dp_size:
        if normalized_removed is not None:
            raise ValueError(
                "removed_dp_ranks is only valid when scaling down "
                f"(current dp_size={cur_dp_size}, target={new_dp_size})."
            )
        num_to_add = new_dp_size - cur_dp_size
        active_set = set(cur_active)
        free_slots = [r for r in range(max_dp_size) if r not in active_set]
        if len(free_slots) < num_to_add:
            raise ValueError(
                f"Not enough free DP rank slots below --elastic-ep-max-dp-size "
                f"({max_dp_size}) to add {num_to_add} ranks "
                f"(active={cur_active})."
            )
        added = free_slots[:num_to_add]
        return sorted(cur_active + added), added, []

    # Scale-down path.
    num_to_remove = cur_dp_size - new_dp_size
    if normalized_removed is None:
        resolved_removed = cur_active[-num_to_remove:]
    else:
        if len(normalized_removed) != num_to_remove:
            raise ValueError(
                f"Expected {num_to_remove} rank(s) in removed_dp_ranks to scale "
                f"from {cur_dp_size} to {new_dp_size}, got {normalized_removed}."
            )
        active_set = set(cur_active)
        invalid = [r for r in normalized_removed if r not in active_set]
        if invalid:
            raise ValueError(
                f"removed_dp_ranks {invalid} are not in active DP ranks {cur_active}."
            )
        resolved_removed = normalized_removed

    if leader_dp_rank in resolved_removed:
        raise NotImplementedError(
            f"Removing the DP leader rank ({leader_dp_rank}) is not supported "
            "yet; leader handoff will be added in a follow-up."
        )

    removed_set = set(resolved_removed)
    new_active = [r for r in cur_active if r not in removed_set]
    return new_active, [], resolved_removed


def build_active_global_ranks(
    active_dp_ranks: Sequence[int], inner_world_size: int
) -> list[int]:
    """Expand active DP rank slots into global worker ranks.

    Each DP slot `dp_r` owns `[dp_r * inner_world_size, (dp_r + 1) * inner_world_size)`.
    """
    return [
        dp_rank * inner_world_size + inner_rank
        for dp_rank in active_dp_ranks
        for inner_rank in range(inner_world_size)
    ]


def build_scale_down_ep_rank_mapping(
    old_active_dp_ranks: Sequence[int],
    new_active_dp_ranks: Sequence[int],
    ep_ranks_per_dp: int,
) -> dict[int, int]:
    """Map old dense EP ranks to new dense EP ranks (or `-1` if removed).

    Args:
        old_active_dp_ranks: Sorted active DP slots before scale-down.
        new_active_dp_ranks: Sorted active DP slots after scale-down.
        ep_ranks_per_dp: Number of EP ranks per DP rank (`tp_size * pcp_size`).

    Returns:
        Dictionary `{old_dense_ep_rank: new_dense_ep_rank_or_minus_one}`.

    """
    new_dp_pos = {dp_rank: idx for idx, dp_rank in enumerate(new_active_dp_ranks)}
    mapping: dict[int, int] = {}
    for old_dp_pos, dp_rank in enumerate(old_active_dp_ranks):
        target_dp_pos = new_dp_pos.get(dp_rank)
        for offset in range(ep_ranks_per_dp):
            old_ep_rank = old_dp_pos * ep_ranks_per_dp + offset
            if target_dp_pos is None:
                mapping[old_ep_rank] = -1
            else:
                mapping[old_ep_rank] = target_dp_pos * ep_ranks_per_dp + offset
    return mapping


def pair_scale_up_weight_transfers(
    old_active_dp_ranks: Sequence[int],
    new_active_dp_ranks: Sequence[int],
) -> tuple[dict[int, list[int]], dict[int, int]]:
    """Pair existing and joining DP ranks in dense `standby_dp_group` rank space.

    Returns:
        `(sender_to_receivers, receiver_to_sender)` keyed by dense rank index in
        `sorted(new_active_dp_ranks)`.

    """
    old_set = set(old_active_dp_ranks)
    new_sorted = sorted(new_active_dp_ranks)
    existing_group_ranks = [i for i, r in enumerate(new_sorted) if r in old_set]
    new_group_ranks = [i for i, r in enumerate(new_sorted) if r not in old_set]

    num_senders = len(existing_group_ranks)
    num_receivers = len(new_group_ranks)
    assert num_senders > 0

    num_dst_per_sender, remainder = divmod(num_receivers, num_senders)
    sender_to_receivers: dict[int, list[int]] = {}
    receiver_to_sender: dict[int, int] = {}

    cursor = 0
    for sender_idx, sender_rank in enumerate(existing_group_ranks):
        count = num_dst_per_sender + (1 if sender_idx < remainder else 0)
        targets = new_group_ranks[cursor : cursor + count]
        cursor += count
        sender_to_receivers[sender_rank] = targets
        for recv_rank in targets:
            receiver_to_sender[recv_rank] = sender_rank

    return sender_to_receivers, receiver_to_sender
