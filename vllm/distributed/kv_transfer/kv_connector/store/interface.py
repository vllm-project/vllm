# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The boundary between core and a KV store.

A store answers which keys it holds and keeps the keys it will serve from
being evicted; core hands it a `StoreLoadJob` per load. Which keys a request
can use is decided by core's prefix-cache rules (`find_prefix_cache_hit`),
never by the store.
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple, overload

from vllm.v1.core.kv_cache_utils import BlockHash


class KVKey(NamedTuple):
    """The KV of one block of a KV cache group, up to a prefix boundary.

    The block of group `group_id` that starts at token `start` holds this KV
    for tokens `[start, end)`: `end` is the block's end, or a hash boundary
    inside the block for a sub-block hit. `block_hash` is the request's
    chained hash of the prefix ending at `end`, so equal keys hold equal KV.
    A load may read a key that ends past the hit; the tokens after the hit
    are computed again.
    """

    group_id: int
    start: int
    end: int
    block_hash: BlockHash


@dataclass(frozen=True)
class KVKeys(Sequence[KVKey]):
    """Keys of one request, without an object per key.

    Group `group_ids[i]`'s keys end at the tokens `ends[i]`, in increasing
    order; each holds the KV of the group's block, of `block_sizes[i]` tokens,
    that holds its end. `block_hashes` are the request's chained hashes,
    `hash_block_size` tokens each, at least up to the last key's end. Indexing
    or iterating builds a `KVKey` per key.
    """

    group_ids: tuple[int, ...]
    block_sizes: tuple[int, ...]
    ends: tuple[list[int], ...]
    block_hashes: Sequence[BlockHash]
    hash_block_size: int

    def __len__(self) -> int:
        return sum(map(len, self.ends))

    @overload
    def __getitem__(self, index: int) -> KVKey: ...

    @overload
    def __getitem__(self, index: slice) -> list[KVKey]: ...

    def __getitem__(self, index: int | slice) -> KVKey | list[KVKey]:
        if isinstance(index, slice):
            return list(self)[index]
        if index < 0:
            index += len(self)
        for i, ends in enumerate(self.ends):
            if 0 <= index < len(ends):
                return self._key(i, ends[index])
            index -= len(ends)
        raise IndexError(index)

    def __iter__(self) -> Iterator[KVKey]:
        for i, ends in enumerate(self.ends):
            for end in ends:
                yield self._key(i, end)

    def _key(self, i: int, end: int) -> KVKey:
        block_size = self.block_sizes[i]
        return KVKey(
            self.group_ids[i],
            (end - 1) // block_size * block_size,
            end,
            self.block_hashes[end // self.hash_block_size - 1],
        )


@dataclass
class StoreLoadJob:
    """KV to copy from a store into a request's GPU blocks: `block_ids[i]` is
    the GPU block of `keys[i]` in its group."""

    request_id: str
    keys: KVKeys
    block_ids: list[int]


class LookupResult(enum.Enum):
    HIT = enum.auto()
    MISS = enum.auto()
    PENDING = enum.auto()
    """Not known yet."""


class StoreLoadBackend(ABC):
    """Scheduler side of a KV store that `StoreLoadPlanner` loads from.

    An internal interface, not a stable API for out-of-tree stores.

    Core calls these methods on the engine thread, so scheduling waits while
    one runs. Keys come with the request's chained hashes
    (`KVKeys.block_hashes`): a store that keeps a key's KV in several objects
    names them by these.
    """

    @abstractmethod
    def lookup(self, request_id: str, keys: KVKeys) -> Sequence[LookupResult] | None:
        """Whether the store holds each of `keys`, or None while no answer is
        known yet. `keys` are those ending past the request's local hit, or all
        of the request's keys after a prefetch.

        Should not block: a key whose answer is not known yet is PENDING, and
        core asks again with the same keys. Core keeps no deadline of its
        own, so a PENDING key must become HIT or MISS within a bounded time;
        a request whose hit needs it waits until then. A store that waits for
        the answer instead stalls scheduling for as long, so it should bound
        the wait.

        Core keeps the returned sequence, so it must not change: an unchanged
        answer returned again as the same sequence lets core reuse its plan.
        """

    def prefetch(self, request_id: str, keys: Callable[[], KVKeys]) -> bool:
        """Start finding the keys `keys()` builds for a request that has just
        arrived, so the answer can be ready when the request is first
        scheduled. Call `keys()` at most once, on the calling thread before
        returning, and only to start a lookup; do not keep it.

        Returns whether a lookup started: core then looks up all of the
        request's keys, those `keys()` builds, rather than those past its local
        hit."""
        return False

    @abstractmethod
    def prepare_load(self, request_id: str, keys: KVKeys) -> Sequence[bool] | None:
        """Keep `keys` from being evicted for their load, for as long as the store
        chooses: core does not report when the load ends.

        Returns whether each key is kept, or None while the store is still
        securing them; core then asks again with the same keys while the
        request's local hit is unchanged. A key not kept is gone, and core
        plans without it.
        """

    @abstractmethod
    def load(self, job: StoreLoadJob) -> None:
        """Copy `job`'s keys, which `prepare_load` kept, into its blocks.

        The load is sent even if its request finishes first: core holds the
        blocks until the load reports.
        """

    def discard_lookup(self, request_id: str) -> None:  # noqa: B027
        """Drop the request's lookup state: its load is planned, another
        source loads its tokens, or it finished. Keys that `prepare_load` kept
        stay kept. Repeated calls are safe."""


class SupportsStorePlanner(ABC):
    """A V1 connector whose KV store side `StoreLoadPlanner` plans.

    An internal interface, not a stable API for out-of-tree connectors.
    """

    @property
    @abstractmethod
    def store_load_backend(self) -> StoreLoadBackend | None:
        """The store side of this connector's scheduler role, or None. Core
        plans its loads for the requests the connector loads nothing for."""

    @property
    def loads_planned_by_core(self) -> bool:
        """Whether core plans every load this connector runs, through its
        `store_load_backend`, rather than the connector's own lookup."""
        return False
