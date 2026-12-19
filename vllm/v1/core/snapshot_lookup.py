# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find the longest resumable prefix in a snapshot index."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_utils import BlockHash

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class SnapshotLookup:
    hash_block_size: int
    alignment: int

    def _positions(self, hashes: Sequence[BlockHash], limit: int) -> range:
        end = min(limit, len(hashes) * self.hash_block_size)
        return range(round_down(end, self.alignment), 0, -self.alignment)

    def candidates(
        self,
        hashes: Sequence[BlockHash],
        limit: int,
        index: Mapping[BlockHash, _T],
        prefix_bound: Callable[[Sequence[BlockHash], int], int] | None = None,
    ) -> Iterator[tuple[int, _T]]:
        """Visit indexed snapshots on the request's path, longest first."""
        if not index:
            return
        positions = self._positions(hashes, limit)
        # A recent turn usually hits near the end. Only pay to bound a long
        # miss after probing the last 64 positions directly.
        if prefix_bound is not None and len(positions) > 128:
            for p in positions[:64]:
                entry = index.get(hashes[p // self.hash_block_size - 1])
                if entry is not None:
                    yield p, entry
            positions = self._positions(hashes, prefix_bound(hashes, positions[64]))
        for p in positions:
            entry = index.get(hashes[p // self.hash_block_size - 1])
            if entry is not None:
                yield p, entry
