# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find the longest resumable prefix using one batch of lookup results."""

from collections.abc import Iterator, Mapping, Sequence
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
        self, hashes: Sequence[BlockHash], limit: int, index: Mapping[BlockHash, _T]
    ) -> Iterator[tuple[int, _T]]:
        """Visit local nodes or a store's snapshot descriptors, longest first."""
        if index:
            for p in self._positions(hashes, limit):
                entry = index.get(hashes[p // self.hash_block_size - 1])
                if entry is not None:
                    yield p, entry
