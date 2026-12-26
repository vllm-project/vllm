# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import pytest

from vllm.v1.kv_offload.base import OffloadKey, make_offload_key
from vllm.v1.kv_offload.cpu.policies.eviction_index import (
    _SUBLIST_LOAD,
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
