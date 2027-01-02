# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import pytest

from vllm.v1.kv_offload.base import OffloadKey, make_offload_key
from vllm.v1.kv_offload.cpu.policies.eviction_index import (
    _SUBLIST_LOAD,
    EvictionIndex,
    _SortedEntries,
)


def _key(i: int) -> OffloadKey:
    return make_offload_key(i.to_bytes(8, "big"), i % 3)


def test_sorted_entries_matches_sorted_list_across_sublist_splits():
    rng = random.Random(0)
    entries: _SortedEntries[tuple[int, int]] = _SortedEntries()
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
    entries: _SortedEntries[int] = _SortedEntries()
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
    idx_sorted: EvictionIndex[int] = EvictionIndex()
    idx_inc: EvictionIndex[int] = EvictionIndex()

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
    tail_only: EvictionIndex[int] = EvictionIndex()
    tail_only.add_sorted([(1, _key(1)), (2, _key(2))])
    assert list(tail_only) == [(1, _key(1)), (2, _key(2))]
    for k in list(idx_sorted.tail):
        idx_sorted.discard(k)
    assert not idx_sorted.tail
    assert [r for r, _ in idx_sorted] == [10, 15, 20, 30, 35, 45]


def test_sorted_entries_add_sorted_and_pop_first_across_sublists():
    entries: _SortedEntries[tuple[int, int]] = _SortedEntries()
    expected: list[tuple[tuple[int, int], OffloadKey]] = []

    # Seed from empty with a multi-sublist batch.
    seed = [((10, i), _key(i)) for i in range(2 * _SUBLIST_LOAD + 7)]
    entries.add_sorted(seed)
    expected.extend(seed)
    assert list(entries) == expected
    assert len(entries) == len(expected)
    assert len(entries._lists) >= 2

    # Pop partway through lists[0], then insert into lists[0] (triggers front
    # compaction), append past maxes[-1], insert into a middle gap, and insert
    # an interleaved batch spanning multiple sublists.
    popped = [entries.pop_first() for _ in range(17)]
    assert popped == expected[:17]
    expected = expected[17:]
    assert list(entries) == expected

    front_gap = [((5, i), _key(10_000 + i)) for i in range(64)]
    entries.add_sorted(front_gap)
    expected.extend(front_gap)

    append_batch = [((20, i), _key(20_000 + i)) for i in range(128)]
    entries.add_sorted(append_batch)
    expected.extend(append_batch)

    middle_gap = [((15, i), _key(30_000 + i)) for i in range(64)]
    entries.add_sorted(middle_gap)
    expected.extend(middle_gap)

    interleaved = [((r, 500), _key(40_000 + r)) for r in (6, 11, 16, 21)]
    entries.add_sorted(interleaved)
    expected.extend(interleaved)

    expected.sort()
    assert list(entries) == expected
    assert len(entries) == len(expected)

    # Pop across sublist boundaries and verify remaining items match.
    drained = [entries.pop_first() for _ in range(_SUBLIST_LOAD + 25)]
    assert drained == expected[: _SUBLIST_LOAD + 25]
    expected = expected[_SUBLIST_LOAD + 25 :]
    assert list(entries) == expected
    assert len(entries) == len(expected)

    # Removing an item after front pops still raises ValueError on miss and
    # updates maxes cleanly when removing the last item of lists[0].
    with pytest.raises(ValueError):
        entries.remove(drained[0])
    last_in_first = entries._lists[0][-1]
    entries.remove(last_in_first)
    expected.remove(last_in_first)
    assert list(entries) == expected
    assert len(entries) == len(expected)


def test_eviction_index_pop_first_matches_sorted_order():
    idx: EvictionIndex[int] = EvictionIndex()
    # Build interleaved sorted_entries and tail across multiple sublists.
    idx.add(_key(5000), 5000)
    idx.add_sorted([(i * 2, _key(i * 2)) for i in range(_SUBLIST_LOAD + 40)])
    idx.add_sorted([(5000 + i * 2 + 1, _key(5000 + i * 2 + 1)) for i in range(20)])
    idx.add_sorted([(5000 + i * 2, _key(5000 + i * 2)) for i in range(1, 20)])

    expected_keys = [key for _, key in idx]
    assert len(idx) == len(expected_keys)
    popped = [idx.pop_first() for _ in range(len(expected_keys))]
    assert popped == expected_keys
    assert len(idx) == 0
    assert list(idx) == []


def test_eviction_index_discard_many_handles_contiguous_and_straddling_runs():
    idx: EvictionIndex[tuple[int, int]] = EvictionIndex()
    # Force provisional batches into sorted_entries by seeding tail above them.
    idx.add(_key(999_999), (10_000, 0))
    batches: list[list[tuple[tuple[int, int], OffloadKey]]] = []
    next_id = 0
    for req_rank in range(1, 30):
        batch = [((req_rank, -pos), _key(next_id + pos)) for pos in range(64, 0, -1)]
        next_id += 64
        idx.add_sorted(batch)
        batches.append(batch)

    assert len(idx.sorted_entries._lists) >= 2
    expected = dict(
        [(key, rank) for batch in batches for rank, key in batch]
        + [(_key(999_999), (10_000, 0))]
    )

    # Discard a front batch, a middle contiguous batch, a sublist-straddling
    # batch, a tail key, duplicates, and unknown keys.
    straddle_idx = len(idx.sorted_entries._lists[0]) // 64
    to_remove = [
        *(k for _, k in batches[0]),
        *(k for _, k in batches[3]),
        *(k for _, k in batches[straddle_idx]),
        *(k for _, k in batches[0][:4]),  # duplicates
        _key(999_999),  # tail key
        _key(888_888),  # missing key
    ]
    idx.discard_many(to_remove)
    for k in to_remove:
        expected.pop(k, None)

    expected_sorted = sorted((rank, key) for key, rank in expected.items())
    assert list(idx) == expected_sorted
    assert len(idx) == len(expected_sorted)
    assert len(idx.sorted_entries) == len(idx.sorted_ranks)
