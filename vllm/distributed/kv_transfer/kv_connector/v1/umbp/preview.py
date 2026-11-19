# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded advisory residency snapshots for scheduler ordering."""

import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor


class LookupPreview:
    def __init__(
        self, capacity: int = 64, ttl: float = 10.0, pending_limit: int = 2
    ) -> None:
        if capacity <= 0 or ttl <= 0 or pending_limit <= 0:
            raise ValueError("preview bounds and ttl must be positive")
        self.capacity = capacity
        self.ttl = ttl
        self.pending_limit = pending_limit
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="umbp-preview"
        )
        self._entries: OrderedDict[
            Hashable,
            Future[tuple[float, list[bool] | None]] | tuple[float, int],
        ] = OrderedDict()
        self._retired: set[Future] = set()

    @staticmethod
    def _lookup(
        lookup: Callable[[Sequence[Sequence[str]]], Sequence[bool | None]],
        objects: tuple[tuple[str, ...], ...],
    ) -> tuple[float, list[bool] | None]:
        hits: list[bool] | None
        try:
            hits = [bool(hit) for hit in lookup(objects)]
            if len(hits) != sum(len(keys) for keys in objects):
                hits = None
        except Exception:
            hits = None
        return time.monotonic(), hits

    def get(
        self,
        identity: Hashable,
        lookup: Callable[[Sequence[Sequence[str]]], Sequence[bool | None]],
        objects: tuple[tuple[str, ...], ...]
        | Callable[[], tuple[tuple[str, ...], ...]],
        reduce: Callable[[list[bool]], int],
    ) -> int | None:
        """Return a reduced fresh snapshot, or ``None`` while unavailable.

        Large per-object lookup replies live only until the scheduler reduces
        them. Completed entries retain one integer, and only ``pending_limit``
        materialized lookups may be queued at once.
        """
        self._retired = {future for future in self._retired if not future.done()}
        now = time.monotonic()
        entry = self._entries.get(identity)
        if entry is not None:
            if isinstance(entry, Future):
                if not entry.done():
                    return None
                completed, hits = entry.result()
                if now - completed < self.ttl:
                    value = 0 if hits is None else reduce(hits)
                    self._entries[identity] = (completed, value)
                    self._entries.move_to_end(identity)
                    return value
            else:
                completed, value = entry
                if now - completed < self.ttl:
                    self._entries.move_to_end(identity)
                    return value
            del self._entries[identity]

        # Remove only expired entries. Evicting a fresh result to preview a
        # different request causes a large waiting queue to thrash forever.
        for key, old in list(self._entries.items()):
            if isinstance(old, Future):
                if not old.done():
                    continue
                completed, _ = old.result()
            else:
                completed, _ = old
            if now - completed >= self.ttl:
                del self._entries[key]
        if len(self._entries) >= self.capacity:
            return None
        # Completed futures still retain a large reply until it is reduced.
        pending = len(self._retired) + sum(
            isinstance(old, Future) for old in self._entries.values()
        )
        if pending >= self.pending_limit:
            return None
        materialized = objects() if callable(objects) else objects
        self._entries[identity] = self._executor.submit(
            self._lookup, lookup, materialized
        )
        return None

    def clear(self) -> None:
        for entry in self._entries.values():
            if not isinstance(entry, Future):
                continue
            if not entry.cancel() and not entry.done():
                self._retired.add(entry)
        self._entries.clear()

    def close(self) -> None:
        self.clear()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._retired.clear()
