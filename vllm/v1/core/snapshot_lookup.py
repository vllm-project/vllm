# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find the longest resumable prefix using one batch of lookup results."""

from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import TypeVar

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import PrefixLookupGroup

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class SnapshotLookup:
    hash_block_size: int
    alignment: int

    def _positions(self, hashes: Sequence[BlockHash], limit: int) -> range:
        end = min(limit, len(hashes) * self.hash_block_size)
        return range(round_down(end, self.alignment), 0, -self.alignment)

    def candidates(
        self, hashes: Sequence[BlockHash], limit: int, index: Mapping[BlockHash, _T]
    ) -> Iterator[tuple[int, _T]]:
        """Visit local nodes or a store's snapshot descriptors, longest first."""
        if index:
            for p in self._positions(hashes, limit):
                entry = index.get(hashes[p // self.hash_block_size - 1])
                if entry is not None:
                    yield p, entry

    def match_blocks(
        self,
        hashes: Sequence[BlockHash],
        limit: int,
        groups: Sequence[PrefixLookupGroup],
        available: Set[tuple[int, bytes]],
    ) -> int:
        """Resolve a block store's keys to the same logical prefix boundary.

        A longer KV block can supply a shorter tail. Recurrent states must
        match the exact boundary. Adjacent candidates can share a window.
        """
        unit = self.hash_block_size
        limit = min(limit, len(hashes) * unit)

        def present(group: PrefixLookupGroup, p: int) -> bool:
            key = bytes(hashes[p // unit - 1])
            return all((gid, key) in available for gid in group.group_ids)

        windows = []
        for group in groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                windows.append(group)
                continue
            size = group.block_size
            # The last sampleable position can be inside a stored block.
            # Look up to its end, then cap reuse at the original limit.
            upper = min(len(hashes) * unit, cdiv(limit, size) * size)
            end = 0
            for p in range(size, upper + 1, size):
                if not present(group, p):
                    break
                end = p
            if self.alignment < size:
                top = min(upper, end + size - unit)
                for p in range(round_down(top, unit), end, -unit):
                    if present(group, p):
                        end = p
                        break
            limit = min(limit, end)

        if not windows:
            return round_down(limit, self.alignment)

        # Each earlier window can reuse the overlap with the previous one.
        # checked[j] is the first complete block already verified for group j.
        checked = [limit + 1] * len(windows)

        def covers(j: int, group: PrefixLookupGroup, p: int) -> bool:
            start, end = group.get_required_context_block_range(p, p)
            if start == end:
                return True
            size = group.block_size
            if p % size:
                if not present(group, p):
                    return False
                end -= 1
            checked[j] = min(end, checked[j])
            while checked[j] > start:
                if not present(group, checked[j] * size):
                    return False
                checked[j] -= 1
            return True

        for p in self._positions(hashes, limit):
            if all(covers(j, group, p) for j, group in enumerate(windows)):
                return p
        return 0
