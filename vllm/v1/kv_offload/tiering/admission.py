# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store admission: how much of the primary tier one store may take.

The tiering manager asks a StoreAdmissionPolicy how many new chunks a store
may admit. The policy is a pure function of a StoreCapacity snapshot. The
manager rounds the answer down to whole aligned units, lowest positions first,
and reports the rest in keys_to_retry.

Configured through kv_connector_extra_config, like cache_policy:
  - store_admission_policy: a registered name ("bounded") or an out-of-tree
    class name paired with store_admission_policy_module_path.
  - store_admission_policy_module_path: (optional) import path of that class.
Without store_admission_policy, stores are bounded by the allocator alone.
"""

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, NamedTuple


class StoreCapacity(NamedTuple):
    """The primary tier as one store sees it, in chunks."""

    total: int
    free: int
    # Idle chunks that a store may evict.
    evictable: int
    # Chunks being written (GPU to primary, or a promotion) right now.
    write_pending: int
    # Chunks charged by earlier stores that are still staging: being written,
    # or read by a cascade to a secondary tier.
    staging_held: int
    # The part of staging_held that this request charged.
    request_staged: int
    # The fewest new chunks one aligned unit can need.
    unit_chunks: int
    # A promotion found the primary tier full a few steps ago.
    reads_starved: bool = False

    @property
    def admissible(self) -> int:
        """Chunks a store could claim now."""
        return self.free + self.evictable


class StoreAdmissionPolicy(ABC):
    """Bounds the new chunks a store may take from the primary tier.

    A policy is built as `cls(extra_config, num_chunks, unit_chunks)`, with the
    connector's extra config, the chunks in the primary pool and the fewest new
    chunks one aligned unit can need. It raises ValueError for limits that
    could never admit a unit.
    """

    def __init__(
        self, extra_config: Mapping[str, Any], num_chunks: int, unit_chunks: int
    ):
        self.num_chunks = num_chunks
        self.unit_chunks = unit_chunks

    @abstractmethod
    def limit(self, cap: StoreCapacity, n_offered_new: int, *, drain: bool) -> int:
        """How many of the n_offered_new chunks this store may admit now.

        Args:
            cap: the capacity snapshot.
            n_offered_new: offered chunks that would take a new primary chunk.
            drain: the store continues a finished request, so the chunks that are not
                admitted are lost.

        Returns:
            A count from 0 to n_offered_new.

        """


class BoundedStoreAdmissionPolicy(StoreAdmissionPolicy):
    """Bounds each store, and keeps room for loads while loads are starved.

    Stores take whatever the primary tier can give. Holding chunks back only
    pays off for loads that would otherwise be refused, so the batch, the
    in-flight bound and the read reserve apply only while a promotion has
    recently found the primary tier full. Holding chunks back at other times
    leaves them idle and loses stores.

    Parameters (extra_config):
      - store_batch_chunks (required): new chunks per store, while loads are
        starved.
      - store_max_inflight_chunks (default 512): chunks staging at once, while
        loads are starved.
      - store_read_reserve_chunks (default 128): admissible chunks that a
        store leaves for promotions, while loads are starved.
      - store_max_request_chunks (default none): chunks one request may have
        staging at once.

    A drain store ignores all four and takes what the allocator can give.
    """

    def __init__(
        self, extra_config: Mapping[str, Any], num_chunks: int, unit_chunks: int
    ):
        super().__init__(extra_config, num_chunks, unit_chunks)
        batch = extra_config.get("store_batch_chunks")
        inflight = extra_config.get("store_max_inflight_chunks", 512)
        reserve = extra_config.get("store_read_reserve_chunks", 128)
        per_request = extra_config.get("store_max_request_chunks")
        if (
            type(batch) is not int
            or batch <= 0
            or type(inflight) is not int
            or inflight < batch
            or type(reserve) is not int
            or reserve < 0
            or (
                per_request is not None
                and (type(per_request) is not int or per_request <= 0)
            )
        ):
            raise ValueError("Invalid store admission limits")
        admissible = min(inflight, num_chunks - reserve, per_request or inflight)
        if unit_chunks > admissible:
            # Such limits would silently disable offloading.
            raise ValueError(
                f"Store admission can admit at most {admissible} chunks, but one "
                f"aligned unit needs {unit_chunks}"
            )
        self.batch = batch
        self.max_inflight = inflight
        self.read_reserve = reserve
        self.max_request = per_request

    def limit(self, cap: StoreCapacity, n_offered_new: int, *, drain: bool) -> int:
        if drain:
            return min(n_offered_new, cap.admissible)
        room = cap.admissible
        if cap.reads_starved:
            room = min(
                # A batch is never smaller than one unit.
                max(self.batch, cap.unit_chunks),
                self.max_inflight - cap.staging_held,
                cap.admissible - self.read_reserve,
            )
        if self.max_request is not None:
            room = min(room, self.max_request - cap.request_staged)
        return max(0, min(n_offered_new, room))


_REGISTRY: dict[str, type[StoreAdmissionPolicy]] = {
    "bounded": BoundedStoreAdmissionPolicy
}


def create_store_admission_policy(
    extra_config: Mapping[str, Any], num_chunks: int, unit_chunks: int
) -> StoreAdmissionPolicy | None:
    """Build the configured policy, or None when none is configured."""
    name = extra_config.get("store_admission_policy")
    if name is None:
        return None
    module_path = extra_config.get("store_admission_policy_module_path")
    if name in _REGISTRY:
        policy_cls = _REGISTRY[name]
    elif module_path is None:
        raise ValueError(
            f"Unknown store admission policy: {name!r}. Supported: "
            f"{list(_REGISTRY)}. For an out-of-tree policy, also set "
            "store_admission_policy_module_path."
        )
    else:
        policy_cls = getattr(importlib.import_module(module_path), name)
        if not (
            isinstance(policy_cls, type)
            and issubclass(policy_cls, StoreAdmissionPolicy)
        ):
            raise ValueError(f"{name!r} is not a StoreAdmissionPolicy")
    return policy_cls(extra_config, num_chunks, unit_chunks)
