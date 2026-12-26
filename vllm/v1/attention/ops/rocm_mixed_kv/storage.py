# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Budgeting and ownership for a write-through native KV sidecar."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class MixedKVCapacity:
    """Capacity in physical bytes, including the scheduler's null block."""

    num_blocks: int
    packed_bytes: int
    native_bytes: int
    metadata_bytes: int
    workspace_bytes: int
    packed_padding_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.packed_bytes
            + self.native_bytes
            + self.metadata_bytes
            + self.workspace_bytes
            + self.packed_padding_bytes
        )

    @classmethod
    def from_budget(
        cls,
        budget_bytes: int,
        packed_page_bytes: int,
        native_page_bytes: int,
        num_native_slots: int,
        workspace_bytes: int = 0,
        fixed_metadata_bytes: int = 0,
        packed_alignment: int = 1,
    ) -> "MixedKVCapacity":
        if min(packed_page_bytes, native_page_bytes, packed_alignment) <= 0:
            raise ValueError("KV page sizes and alignment must be positive")
        if (
            min(budget_bytes, num_native_slots, workspace_bytes, fixed_metadata_bytes)
            < 0
        ):
            raise ValueError("KV budget and reservations must be non-negative")
        native_bytes = native_page_bytes * num_native_slots
        reserved = native_bytes + workspace_bytes + fixed_metadata_bytes
        # One device int32 map entry per logical block. The map is group shared.
        available = budget_bytes - reserved
        num_blocks = available // (packed_page_bytes + 4)
        packed_bytes = num_blocks * packed_page_bytes
        padding = -packed_bytes % packed_alignment
        while num_blocks >= 2 and packed_bytes + padding + 4 * num_blocks > available:
            num_blocks -= 1
            packed_bytes -= packed_page_bytes
            padding = -packed_bytes % packed_alignment
        if num_blocks < 2:
            raise ValueError("MixedKV budget must hold a null block and a usable block")
        if num_native_slots >= num_blocks:
            raise ValueError("MixedKV native slots must fit within the usable blocks")
        return cls(
            num_blocks,
            packed_bytes,
            native_bytes,
            fixed_metadata_bytes + 4 * num_blocks,
            workspace_bytes,
            padding,
        )


class NativePagePolicy:
    """Best-effort recency for a single homogeneous logical block pool.

    Inputs come from the scheduler. `allocated` contains fresh allocations,
    excluding prefix hits. `recent` lists eligible logical pages from most to
    least preferred. `started` contains pages receiving their first token in
    this step. Only fresh generations that have never been written may gain a
    native slot. Once demoted, a generation reads its permanent packed copy.

    Changes are applied before KV writes, after all consumers of the previous
    map have been enqueued on the same stream.
    """

    def __init__(self, num_slots: int) -> None:
        if num_slots < 0:
            raise ValueError("Native slot count must be non-negative")
        self.slots: dict[int, int] = {}
        self._free_slots = list(reversed(range(num_slots)))
        self._unwritten: set[int] = set()

    def update(
        self,
        allocated: Iterable[int],
        recent: Iterable[int],
        started: Iterable[int],
    ) -> dict[int, int]:
        changed: dict[int, int] = {}

        def evict(block: int) -> None:
            self._free_slots.append(self.slots.pop(block))
            changed[block] = -1

        for block in allocated:
            if block == 0:
                continue
            if block in self.slots:
                evict(block)
            self._unwritten.add(block)

        started_blocks = set(started)
        eligible_new = self._unwritten.intersection(started_blocks)
        candidates = set(self.slots) | eligible_new
        selected = list(dict.fromkeys(block for block in recent if block in candidates))
        selected = selected[: len(self.slots) + len(self._free_slots)]
        for block in self.slots.keys() - set(selected):
            evict(block)
        for block in selected:
            if block in eligible_new:
                slot = self._free_slots.pop()
                self.slots[block] = slot
                changed[block] = slot

        self._unwritten.difference_update(started_blocks)
        return changed
