# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A primary tier owned outside the offload core."""

import threading
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence

import numpy as np

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext


class RegionPrimary(ABC):
    """The primary tier of one cache group's keys, whose rows are an extra KV
    region allocated and evicted by its owner rather than by the CPU primary.

    The tiering manager routes the keys it `owns` here. Rows are indices
    within the region. The owner may change its index only from the scheduler
    thread: calls made on other threads are recorded and applied in
    `on_schedule_end`, and a key they cannot pin is reported pending.

    The owner stores the keys it makes readable through the manager's
    `complete_region_store`.
    """

    @abstractmethod
    def owns(self, key: OffloadKey) -> bool: ...

    @abstractmethod
    def lookup(self, key: OffloadKey) -> LookupResult:
        """HIT, readable and pinnable now; HIT_PENDING, being restored or
        readable but not pinnable on this thread; MISS otherwise."""

    @abstractmethod
    def can_restore_for(self, req_id: str) -> bool: ...

    @abstractmethod
    def prepare_read(self, keys: Collection[OffloadKey]) -> np.ndarray:
        """Pin readable keys; returns their rows."""

    @abstractmethod
    def complete_read(self, keys: Collection[OffloadKey]) -> None: ...

    @abstractmethod
    def reserve_restores(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> bool:
        """Claim every one of `keys` for a restore into the region, or none."""

    @abstractmethod
    def cancel_restores(self, keys: Collection[OffloadKey]) -> None: ...

    @abstractmethod
    def allocate_restores(self, keys: Sequence[OffloadKey]) -> np.ndarray | None:
        """Rows to restore reserved keys into, or None (reservations dropped)."""

    @abstractmethod
    def complete_restore(
        self,
        keys: Collection[OffloadKey],
        success: bool,
        release: threading.Event | None = None,
    ) -> None:
        """A failed restore's row is reused only once `release` is set."""

    @abstractmethod
    def on_schedule_end(self) -> dict[str, list[OffloadKey]]:
        """Apply recorded calls and publish landed restores; returns the keys
        whose restore failed, by request."""

    @abstractmethod
    def has_pending_work(self) -> bool:
        """Whether recorded calls wait for `on_schedule_end`."""

    @abstractmethod
    def reset(self) -> None:
        """Drop restores and pins; every transfer must have finished."""
