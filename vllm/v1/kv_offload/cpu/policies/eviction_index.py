# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import heapq
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from itertools import chain, islice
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

    __slots__ = ("_head", "_len", "_lists", "_maxes")

    def __init__(self) -> None:
        self._lists: list[list[_IndexEntry[_RankT]]] = []
        self._maxes: list[_IndexEntry[_RankT]] = []
        self._len = 0
        self._head = 0

    def __len__(self) -> int:
        return self._len

    @property
    def first(self) -> _IndexEntry[_RankT]:
        return self._lists[0][self._head]

    @property
    def last(self) -> _IndexEntry[_RankT]:
        return self._maxes[-1]

    def __iter__(self) -> Iterator[_IndexEntry[_RankT]]:
        if not self._lists:
            return
        if self._head:
            yield from islice(self._lists[0], self._head, None)
            for sublist in self._lists[1:]:
                yield from sublist
        else:
            for sublist in self._lists:
                yield from sublist

    def clear(self) -> None:
        self._lists.clear()
        self._maxes.clear()
        self._len = 0
        self._head = 0

    def _split_sublist(self, i: int) -> None:
        sublist = self._lists[i]
        if len(sublist) <= 2 * _SUBLIST_LOAD:
            return
        if len(sublist) <= 3 * _SUBLIST_LOAD:
            upper = sublist[_SUBLIST_LOAD:]
            del sublist[_SUBLIST_LOAD:]
            self._maxes[i] = sublist[-1]
            self._lists.insert(i + 1, upper)
            self._maxes.insert(i + 1, upper[-1])
            return
        chunks = [
            sublist[k : k + _SUBLIST_LOAD]
            for k in range(0, len(sublist), _SUBLIST_LOAD)
        ]
        self._lists[i : i + 1] = chunks
        self._maxes[i : i + 1] = [chunk[-1] for chunk in chunks]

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
            if i == 0 and self._head:
                del lists[0][: self._head]
                self._head = 0
            lists[i].append(entry)
            maxes[i] = entry
        else:
            if i == 0 and self._head:
                del lists[0][: self._head]
                self._head = 0
            bisect.insort(lists[i], entry)
        self._split_sublist(i)
        self._len += 1

    def add_sorted(self, entries: Sequence[_IndexEntry[_RankT]]) -> None:
        """Insert distinct entries already sorted in strictly ascending order."""
        if not entries:
            return
        if len(entries) == 1:
            self.add(entries[0])
            return
        lists, maxes = self._lists, self._maxes
        if not maxes:
            chunks = [
                list(entries[k : k + _SUBLIST_LOAD])
                for k in range(0, len(entries), _SUBLIST_LOAD)
            ]
            lists.extend(chunks)
            maxes.extend(chunk[-1] for chunk in chunks)
            self._len += len(entries)
            return
        i = bisect.bisect_left(maxes, entries[0])
        if i == len(maxes):
            i -= 1
            if i == 0 and self._head:
                del lists[0][: self._head]
                self._head = 0
            lists[i].extend(entries)
            maxes[i] = entries[-1]
            self._split_sublist(i)
            self._len += len(entries)
            return
        if entries[-1] <= maxes[i]:
            sublist = lists[i]
            lo = self._head if i == 0 else 0
            j = bisect.bisect_left(sublist, entries[0], lo=lo)
            if j == len(sublist) or entries[-1] < sublist[j]:
                if i == 0 and self._head:
                    del sublist[: self._head]
                    j -= self._head
                    self._head = 0
                sublist[j:j] = entries
                if j + len(entries) == len(sublist):
                    maxes[i] = sublist[-1]
                self._split_sublist(i)
                self._len += len(entries)
                return
        for entry in entries:
            self.add(entry)

    def pop_first(self) -> _IndexEntry[_RankT]:
        sublist = self._lists[0]
        entry = sublist[self._head]
        self._head += 1
        self._len -= 1
        if self._head == len(sublist):
            del self._lists[0]
            del self._maxes[0]
            self._head = 0
        return entry

    def remove(self, entry: _IndexEntry[_RankT]) -> None:
        lists, maxes = self._lists, self._maxes
        if lists and lists[0][self._head] == entry:
            sublist = lists[0]
            self._head += 1
            self._len -= 1
            if self._head == len(sublist):
                del lists[0]
                del maxes[0]
                self._head = 0
            return
        i = bisect.bisect_left(maxes, entry)
        if i == len(maxes):
            raise ValueError(f"{entry!r} not in index")
        sublist = lists[i]
        lo = self._head if i == 0 else 0
        j = bisect.bisect_left(sublist, entry, lo=lo)
        if j == len(sublist) or sublist[j] != entry:
            raise ValueError(f"{entry!r} not in index")
        del sublist[j]
        self._len -= 1
        if len(sublist) == lo:
            del lists[i]
            del maxes[i]
            if i == 0:
                self._head = 0
        elif j == len(sublist):
            maxes[i] = sublist[-1]

    def remove_sorted(self, entries: Sequence[_IndexEntry[_RankT]]) -> None:
        """Remove distinct present entries sorted in strictly ascending order."""
        if not entries:
            return
        if len(entries) == 1:
            self.remove(entries[0])
            return
        lists, maxes = self._lists, self._maxes
        i = bisect.bisect_left(maxes, entries[0])
        if i < len(maxes) and entries[-1] <= maxes[i]:
            sublist = lists[i]
            lo = self._head if i == 0 else 0
            j = bisect.bisect_left(sublist, entries[0], lo=lo)
            m = len(entries)
            if (
                j + m <= len(sublist)
                and sublist[j] == entries[0]
                and sublist[j + m - 1] == entries[-1]
            ):
                if i == 0 and j == self._head:
                    self._head += m
                    self._len -= m
                    if self._head == len(sublist):
                        del lists[0]
                        del maxes[0]
                        self._head = 0
                    return
                del sublist[j : j + m]
                self._len -= m
                if len(sublist) == lo:
                    del lists[i]
                    del maxes[i]
                    if i == 0:
                        self._head = 0
                elif j == len(sublist):
                    maxes[i] = sublist[-1]
                return
        for entry in entries:
            self.remove(entry)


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

    def __len__(self) -> int:
        return len(self.tail) + len(self.sorted_ranks)

    def pop_first(self) -> OffloadKey:
        """Remove and return the key with the smallest (rank, key)."""
        tail = self.tail
        sorted_ranks = self.sorted_ranks
        if not sorted_ranks:
            key, _ = tail.popitem(last=False)
            return key
        if not tail:
            _, key = self.sorted_entries.pop_first()
            del sorted_ranks[key]
            return key
        sorted_first = self.sorted_entries.first
        tail_key = next(iter(tail))
        if sorted_first < (tail[tail_key], tail_key):
            self.sorted_entries.pop_first()
            key = sorted_first[1]
            del sorted_ranks[key]
            return key
        tail.popitem(last=False)
        return tail_key

    def discard(self, key: OffloadKey) -> None:
        if self.tail.pop(key, None) is None:
            rank = self.sorted_ranks.pop(key, None)
            if rank is not None:
                self.sorted_entries.remove((rank, key))

    def discard_many(self, keys: Iterable[OffloadKey]) -> None:
        tail = self.tail
        sorted_ranks = self.sorted_ranks
        if not sorted_ranks:
            for key in keys:
                tail.pop(key, None)
            return
        removed_sorted: list[_IndexEntry[_RankT]] = []
        for key in keys:
            if tail.pop(key, None) is None:
                rank = sorted_ranks.pop(key, None)
                if rank is not None:
                    removed_sorted.append((rank, key))
        if removed_sorted:
            if len(removed_sorted) == 1:
                self.sorted_entries.remove(removed_sorted[0])
            else:
                removed_sorted.sort()
                self.sorted_entries.remove_sorted(removed_sorted)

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

        if entries[-1] > bound:
            split = bisect.bisect_right(entries, bound)
            sorted_part = entries[:split]
            for rank, key in entries[split:]:
                tail[key] = rank
        else:
            sorted_part = entries

        self.sorted_entries.add_sorted(sorted_part)
        sorted_ranks = self.sorted_ranks
        for rank, key in sorted_part:
            sorted_ranks[key] = rank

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
