# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded advisory residency snapshots for scheduler ordering."""

import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor


class LookupPreview:
    def __init__(self, capacity: int = 32, ttl: float = 0.25) -> None:
        if capacity <= 0 or ttl <= 0:
            raise ValueError("preview capacity and ttl must be positive")
        self.capacity = capacity
        self.ttl = ttl
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="umbp-preview"
        )
        self._entries: OrderedDict[
            Hashable, Future[tuple[float, list[bool] | None]]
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
    ) -> list[bool] | None:
        """Return a fresh snapshot, or ``None`` while it is unavailable."""
        self._retired = {future for future in self._retired if not future.done()}
        future = self._entries.get(identity)
        if future is not None:
            if not future.done():
                return None
            completed, hits = future.result()
            if time.monotonic() - completed < self.ttl:
                self._entries.move_to_end(identity)
                return hits
            del self._entries[identity]
        if len(self._entries) + len(self._retired) >= self.capacity:
            for key, old in self._entries.items():
                if old.done():
                    del self._entries[key]
                    break
            else:
                return None
        materialized = objects() if callable(objects) else objects
        self._entries[identity] = self._executor.submit(
            self._lookup, lookup, materialized
        )
        return None

    def clear(self) -> None:
        for future in self._entries.values():
            if not future.cancel() and not future.done():
                self._retired.add(future)
        self._entries.clear()

    def close(self) -> None:
        self.clear()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._retired.clear()
