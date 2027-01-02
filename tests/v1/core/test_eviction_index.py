# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import pytest

from vllm.v1.core.eviction_index import (
    _SUBLIST_LOAD,
    EvictionIndex,
    _SortedEntries,
)
from vllm.v1.kv_offload.base import OffloadKey, make_offload_key


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def test_sorted_entries_matches_sorted_list_across_sublist_splits():
    rng = random.Random(0)
    entries: _SortedEntries[OffloadKey, tuple[int, int]] = _SortedEntries()
    expected: list[tuple[tuple[int, int], OffloadKey]] = []
    for i in range(6 * _SUBLIST_LOAD):
        entry = ((rng.randrange(1000), -rng.randrange(1000)), _key(i))
        entries.add(entry)
        expected.append(entry)
    expected.sort()
    assert list(entries) == expected
    assert len(entries._lists) > 1

    rng.shuffle(expected)
    removed, kept = expected[: len(expected) // 2], expected[len(expected) // 2 :]
    for entry in removed:
        entries.remove(entry)
    assert list(entries) == sorted(kept)
    assert len(entries) == len(kept)
    with pytest.raises(ValueError):
        entries.remove(removed[0])


def test_sorted_entries_front_removal_drains_first_sublist():
    entries: _SortedEntries[OffloadKey, int] = _SortedEntries()
    ordered = [(i, _key(i)) for i in range(2 * _SUBLIST_LOAD + 5)]
    for entry in ordered:
        entries.add(entry)
    assert len(entries._lists) > 1
    first_sublist_len = len(entries._lists[0])

    # Remove every item from the front across a sublist boundary.
    for entry in ordered[: first_sublist_len + 3]:
        entries.remove(entry)
    assert list(entries) == ordered[first_sublist_len + 3 :]
    assert len(entries) == len(ordered) - (first_sublist_len + 3)


def test_eviction_index_fast_paths_and_add_sorted_match_incremental_add():
    # Empty-tail re-entry above sorted max, disjoint-range chain iteration,
    # interleaved merge iteration, and add_sorted across all branches.
    idx_sorted: EvictionIndex[OffloadKey, int] = EvictionIndex()
    idx_inc: EvictionIndex[OffloadKey, int] = EvictionIndex()

    # Seed sorted_entries by adding a high key to tail, then lower keys, then
    # discarding the tail key so tail is empty while sorted_entries is non-empty.
    for idx in (idx_sorted, idx_inc):
        idx.add(_key(100), 100)
        for i in (10, 20, 30):
            idx.add(_key(i), i)
        idx.discard(_key(100))

    assert not idx_sorted.tail
    assert len(idx_sorted.sorted_ranks) == 3

    # Adding above sorted max re-enters tail directly.
    idx_inc.add(_key(40), 40)
    idx_sorted.add_sorted([(40, _key(40))])
    assert list(idx_sorted.tail) == [_key(40)]
    assert list(idx_sorted) == list(idx_inc)

    # Disjoint sorted_entries < tail uses fast chain iteration; matches sorted order.
    assert [r for r, _ in idx_sorted] == [10, 20, 30, 40]

    # Batch straddling the bound: <= 40 goes to sorted_entries, > 40 goes to tail.
    batch = [(15, _key(15)), (35, _key(35)), (50, _key(50)), (60, _key(60))]
    for rank, key in batch:
        idx_inc.add(key, rank)
    idx_sorted.add_sorted(batch)

    assert list(idx_sorted.tail.items()) == list(idx_inc.tail.items())
    assert list(idx_sorted.sorted_entries) == list(idx_inc.sorted_entries)
    assert list(idx_sorted) == list(idx_inc)

    # Interleaved entries where sorted_entries.last > first tail entry.
    idx_inc.add(_key(45), 45)
    idx_sorted.add_sorted([(45, _key(45))])
    assert idx_sorted.sorted_entries.last == (45, _key(45))
    assert list(idx_sorted) == list(idx_inc)
    assert [r for r, _ in idx_sorted] == [10, 15, 20, 30, 35, 40, 45, 50, 60]

    # Pure tail-only and sorted-only iteration.
    tail_only: EvictionIndex[OffloadKey, int] = EvictionIndex()
    tail_only.add_sorted([(1, _key(1)), (2, _key(2))])
    assert list(tail_only) == [(1, _key(1)), (2, _key(2))]
    for k in list(idx_sorted.tail):
        idx_sorted.discard(k)
    assert not idx_sorted.tail
    assert [r for r, _ in idx_sorted] == [10, 15, 20, 30, 35, 45]
