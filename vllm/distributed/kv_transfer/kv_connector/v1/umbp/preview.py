# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded local observations for advisory cache-aware admission."""

from collections import OrderedDict


class ResidencyHints:
    # Bound historical metadata independently of request length or pool size.
    # Dropping an old observation makes it unknown; admission still queries KV.
    def __init__(self, capacity: int = 65536) -> None:
        if capacity <= 0:
            raise ValueError("residency hint capacity must be positive")
        self.capacity = capacity
        self._objects: OrderedDict[tuple[int, bytes], bool] = OrderedDict()

    def record(self, identity: tuple[int, bytes], resident: bool) -> None:
        self._objects[identity] = resident
        self._objects.move_to_end(identity)
        if len(self._objects) > self.capacity:
            self._objects.popitem(last=False)

    def get(self, identity: tuple[int, bytes]) -> bool | None:
        """Reading an estimate does not refresh observation or cache recency."""
        return self._objects.get(identity)

    def clear(self) -> None:
        self._objects.clear()
