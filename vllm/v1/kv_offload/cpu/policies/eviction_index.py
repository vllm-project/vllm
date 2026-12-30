# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import heapq
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from itertools import chain
from typing import Generic, TypeAlias, TypeVar

from vllm.v1.kv_offload.base import OffloadKey

_RankT = TypeVar("_RankT", int, tuple[int, int])
_IndexEntry: TypeAlias = tuple[_RankT, OffloadKey]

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
        self._lists: list[list[_IndexEntry[_RankT]]] = []
        self._maxes: list[_IndexEntry[_RankT]] = []
        self._len = 0

    def __len__(self) -> int:
        return self._len

    @property
    def last(self) -> _IndexEntry[_RankT]:
        return self._maxes[-1]

    def __iter__(self) -> Iterator[_IndexEntry[_RankT]]:
        for sublist in self._lists:
            yield from sublist

    def clear(self) -> None:
        self._lists.clear()
        self._maxes.clear()
        self._len = 0

    def add(self, entry: _IndexEntry[_RankT]) -> None:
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

    def remove(self, entry: _IndexEntry[_RankT]) -> None:
        lists, maxes = self._lists, self._maxes
        if lists and lists[0][0] == entry:
            sublist = lists[0]
            del sublist[0]
            self._len -= 1
            if not sublist:
                del lists[0]
                del maxes[0]
            return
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
    """Exact rank order for one retention class.

    Fresh maximum ranks append to the ordered tail in O(1). Entries that
    cannot append go into bounded sorted sublists. Iteration merges both
    parts, and each indexed key has exactly one entry.
    """

    def __init__(self) -> None:
        self.tail: OrderedDict[OffloadKey, _RankT] = OrderedDict()
        self.sorted_entries: _SortedEntries[_RankT] = _SortedEntries()
        self.sorted_ranks: dict[OffloadKey, _RankT] = {}

    def discard(self, key: OffloadKey) -> None:
        if self.tail.pop(key, None) is None:
            rank = self.sorted_ranks.pop(key, None)
            if rank is not None:
                self.sorted_entries.remove((rank, key))

    def add(self, key: OffloadKey, rank: _RankT) -> None:
        tail = self.tail
        if tail:
            last_key = next(reversed(tail))
            if (rank, key) > (tail[last_key], last_key):
                tail[key] = rank
                return
        elif not self.sorted_ranks or (rank, key) > self.sorted_entries.last:
            tail[key] = rank
            return
        self.sorted_entries.add((rank, key))
        self.sorted_ranks[key] = rank

    def add_sorted(self, entries: Sequence[_IndexEntry[_RankT]]) -> None:
        """Insert distinct entries already sorted in strictly ascending order."""
        if not entries:
            return
        tail = self.tail
        if tail:
            last_key = next(reversed(tail))
            bound: _IndexEntry[_RankT] | None = (tail[last_key], last_key)
        elif self.sorted_ranks:
            bound = self.sorted_entries.last
        else:
            bound = None

        if bound is None or entries[0] > bound:
            for rank, key in entries:
                tail[key] = rank
            return

        sorted_add = self.sorted_entries.add
        sorted_ranks = self.sorted_ranks
        for i, entry in enumerate(entries):
            if entry > bound:
                for rank, key in entries[i:]:
                    tail[key] = rank
                return
            sorted_add(entry)
            sorted_ranks[entry[1]] = entry[0]

    def __iter__(self) -> Iterator[_IndexEntry[_RankT]]:
        if not self.sorted_ranks:
            return ((rank, key) for key, rank in self.tail.items())
        if not self.tail:
            return iter(self.sorted_entries)
        tail_entries = ((rank, key) for key, rank in self.tail.items())
        first_tail_key = next(iter(self.tail))
        if self.sorted_entries.last < (
            self.tail[first_tail_key],
            first_tail_key,
        ):
            return chain(self.sorted_entries, tail_entries)
        return heapq.merge(self.sorted_entries, tail_entries)

    def clear(self) -> None:
        self.tail.clear()
        self.sorted_entries.clear()
        self.sorted_ranks.clear()
