# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import heapq
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

from vllm.v1.kv_offload.base import OffloadKey

_RankT = TypeVar("_RankT", int, tuple[int, int])

# Target sublist length of _SortedEntries; a sublist is split at twice this.
_SUBLIST_LOAD = 512


class _SortedEntries(Generic[_RankT]):
    """Sorted list of distinct index entries in sublists of bounded length.

    An insert or remove bisects the per-sublist maxima, then moves at most one
    sublist's worth of elements. Splitting a full sublist or dropping an empty
    one also shifts the per-sublist lists, which is O(number of sublists).
    """

    __slots__ = ("_len", "_lists", "_maxes")

    def __init__(self) -> None:
        self._lists: list[list[tuple[_RankT, OffloadKey]]] = []
        self._maxes: list[tuple[_RankT, OffloadKey]] = []
        self._len = 0

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[tuple[_RankT, OffloadKey]]:
        for sublist in self._lists:
            yield from sublist

    def clear(self) -> None:
        self._lists.clear()
        self._maxes.clear()
        self._len = 0

    def add(self, entry: tuple[_RankT, OffloadKey]) -> None:
        lists, maxes = self._lists, self._maxes
        if not maxes:
            lists.append([entry])
            maxes.append(entry)
            self._len += 1
            return
        i = bisect.bisect_left(maxes, entry)
        if i == len(maxes):
            i -= 1
            lists[i].append(entry)
            maxes[i] = entry
        else:
            bisect.insort(lists[i], entry)
        sublist = lists[i]
        if len(sublist) > 2 * _SUBLIST_LOAD:
            upper = sublist[_SUBLIST_LOAD:]
            del sublist[_SUBLIST_LOAD:]
            maxes[i] = sublist[-1]
            lists.insert(i + 1, upper)
            maxes.insert(i + 1, upper[-1])
        self._len += 1

    def remove(self, entry: tuple[_RankT, OffloadKey]) -> None:
        lists, maxes = self._lists, self._maxes
        i = bisect.bisect_left(maxes, entry)
        if i == len(maxes):
            raise ValueError(f"{entry!r} not in index")
        sublist = lists[i]
        j = bisect.bisect_left(sublist, entry)
        if j == len(sublist) or sublist[j] != entry:
            raise ValueError(f"{entry!r} not in index")
        del sublist[j]
        self._len -= 1
        if not sublist:
            del lists[i]
            del maxes[i]
        elif j == len(sublist):
            maxes[i] = sublist[-1]


class EvictionIndex(Generic[_RankT]):
    """Exact rank order for one eviction bucket.

    Monotonically increasing ranks append to the ordered tail in O(1). Entries
    that cannot append go into bounded sorted sublists. Iteration merges both
    parts, and each indexed key has exactly one entry.
    """

    __slots__ = (
        "tail",
        "sorted_entries",
        "sorted_ranks",
        "_tail_max_key",
        "_tail_max_rank",
    )

    def __init__(self) -> None:
        self.tail: OrderedDict[OffloadKey, _RankT] = OrderedDict()
        self.sorted_entries: _SortedEntries[_RankT] = _SortedEntries()
        self.sorted_ranks: dict[OffloadKey, _RankT] = {}
        self._tail_max_key: OffloadKey | None = None
        self._tail_max_rank: _RankT | None = None

    def __len__(self) -> int:
        return len(self.tail) + len(self.sorted_ranks)

    def discard(self, key: OffloadKey) -> None:
        if self.tail.pop(key, None) is not None:
            if key == self._tail_max_key:
                self._tail_max_key = None
                self._tail_max_rank = None
            return
        rank = self.sorted_ranks.pop(key, None)
        if rank is not None:
            self.sorted_entries.remove((rank, key))

    def discard_many(self, keys: Iterable[OffloadKey]) -> None:
        """Remove a batch of keys known to be present in this index."""
        tail = self.tail
        if not self.sorted_ranks:
            for key in keys:
                del tail[key]
        else:
            sorted_ranks = self.sorted_ranks
            sorted_entries = self.sorted_entries
            for key in keys:
                if tail.pop(key, None) is None:
                    rank = sorted_ranks.pop(key)
                    sorted_entries.remove((rank, key))
        if not tail or (
            self._tail_max_key is not None and self._tail_max_key not in tail
        ):
            self._tail_max_key = None
            self._tail_max_rank = None

    def append_max(self, key: OffloadKey, rank: _RankT) -> None:
        """Append a key whose rank strictly exceeds every indexed rank."""
        self.tail[key] = rank
        self._tail_max_key = key
        self._tail_max_rank = rank

    def add(self, key: OffloadKey, rank: _RankT) -> None:
        tail = self.tail
        if not tail:
            tail[key] = rank
            self._tail_max_key = key
            self._tail_max_rank = rank
            return
        last_key = self._tail_max_key
        last_rank = self._tail_max_rank
        if last_key is None or last_rank is None:
            last_key = next(reversed(tail))
            last_rank = tail[last_key]
            self._tail_max_key = last_key
            self._tail_max_rank = last_rank
        if rank > last_rank or (rank == last_rank and key > last_key):
            tail[key] = rank
            self._tail_max_key = key
            self._tail_max_rank = rank
            return
        self.sorted_entries.add((rank, key))
        self.sorted_ranks[key] = rank

    def iter_keys(self) -> Iterator[OffloadKey]:
        """Iterate keys in ascending rank order without tuple wrapping when sorted."""
        if not self.sorted_ranks:
            return iter(self.tail)
        if not self.tail:
            return (key for _, key in self.sorted_entries)
        tail_entries = ((rank, key) for key, rank in self.tail.items())
        return (key for _, key in heapq.merge(self.sorted_entries, tail_entries))

    def __iter__(self) -> Iterator[tuple[_RankT, OffloadKey]]:
        if not self.sorted_ranks:
            return ((rank, key) for key, rank in self.tail.items())
        if not self.tail:
            return iter(self.sorted_entries)
        tail_entries = ((rank, key) for key, rank in self.tail.items())
        return heapq.merge(self.sorted_entries, tail_entries)

    def clear(self) -> None:
        self.tail.clear()
        self.sorted_entries.clear()
        self.sorted_ranks.clear()
        self._tail_max_key = None
        self._tail_max_rank = None
