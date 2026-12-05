# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from vllm.v1.kv_offload.base import OffloadKey, get_offload_group_idx


class CPUSlabAllocator:
    """Allocate equal-sized slabs, each divided into slots of one size class.

    Slot IDs are interpreted with the key's group. A slab can change size
    class after its last key is removed, so pins protect the whole slab from
    reclamation.
    """

    def __init__(self, num_slabs: int, slots_per_slab: Mapping[int, int]):
        self.num_slabs = num_slabs
        self.slots_per_slab = dict(slots_per_slab)
        self.capacity = num_slabs * max(slots_per_slab.values())
        self.reset()

    def reset(self) -> None:
        self._next_slab = 0
        self._free_slabs: list[int] = []
        self._open: dict[int, dict[int, list[int]]] = {
            n: {} for n in self.slots_per_slab.values()
        }
        self._keys: dict[int, dict[OffloadKey, None]] = {}
        self._pins: Counter[int] = Counter()
        self.resident = 0

    def _size_class(self, key: OffloadKey) -> int:
        return self.slots_per_slab[get_offload_group_idx(key)]

    def slab(self, key: OffloadKey, slot: int) -> int:
        return slot // self._size_class(key)

    @property
    def num_free_slabs(self) -> int:
        return self.num_slabs - self._next_slab + len(self._free_slabs)

    def keys_in_slab(self, slab: int) -> Iterable[OffloadKey]:
        return self._keys[slab]

    def pin(self, key: OffloadKey, slot: int) -> None:
        self._pins[self.slab(key, slot)] += 1

    def unpin(self, key: OffloadKey, slot: int) -> None:
        slab = self.slab(key, slot)
        self._pins[slab] -= 1
        if not self._pins[slab]:
            del self._pins[slab]

    def plan(
        self, keys: Sequence[OffloadKey], protected_slabs: Iterable[int]
    ) -> tuple[int, int, set[int]]:
        """Return the fitting prefix, fresh slab count, and slabs to keep."""
        protected = set(protected_slabs)
        protected.update(self._pins)
        open_slabs = {n: iter(slabs.items()) for n, slabs in self._open.items()}
        remaining: Counter[int] = Counter()
        fresh = 0
        for idx, key in enumerate(keys):
            n = self._size_class(key)
            if not remaining[n]:
                spare = next(open_slabs[n], None)
                if spare is None:
                    if fresh == self.num_slabs - len(protected):
                        return idx, fresh, protected
                    fresh += 1
                    remaining[n] = n
                else:
                    slab, slots = spare
                    if slab not in protected and fresh == self.num_slabs - len(
                        protected
                    ):
                        return idx, fresh, protected
                    protected.add(slab)
                    remaining[n] = len(slots)
            remaining[n] -= 1
        return len(keys), fresh, protected

    def allocate(self, key: OffloadKey) -> int:
        n = self._size_class(key)
        open_slabs = self._open[n]
        if open_slabs:
            slab = next(iter(open_slabs))
        else:
            if self._free_slabs:
                slab = self._free_slabs.pop()
            else:
                assert self._next_slab < self.num_slabs
                slab = self._next_slab
                self._next_slab += 1
            open_slabs[slab] = list(range(n - 1, -1, -1))
            self._keys[slab] = {}
        slots = open_slabs[slab]
        slot = slots.pop()
        if not slots:
            del open_slabs[slab]
        self._keys[slab][key] = None
        self._pins[slab] += 1
        self.resident += 1
        return slab * n + slot

    def free(self, key: OffloadKey, slot: int) -> None:
        n = self._size_class(key)
        slab, index = divmod(slot, n)
        keys = self._keys[slab]
        del keys[key]
        self.resident -= 1
        if keys:
            self._open[n].setdefault(slab, []).append(index)
        else:
            assert slab not in self._pins
            del self._keys[slab]
            self._open[n].pop(slab, None)
            self._free_slabs.append(slab)
