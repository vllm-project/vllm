# SPDX-License-Identifier: Apache-2.0
"""CPU-only read-ahead arena with leases held until H2D completion."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any


@dataclass
class _Entry:
    spec: Any
    future: Future[bool]
    request_ids: set[str]
    users: int = 0


class EmbeddingPrefetchBuffer:
    """Own a disjoint, bounded tail of the existing registered receive slab."""

    def __init__(
        self,
        read: Callable[..., bool],
        *,
        start: int,
        size: int,
        max_items: int | None,
        workers: int = 2,
        byte_limit: int | None = None,
    ) -> None:
        self._read = read
        self.start, self.size, self.max_items = start, size, max_items
        self.byte_limit = size if byte_limit is None else byte_limit
        if not 0 < self.byte_limit <= size:
            raise ValueError("Prefetch quota must fit within shared CPU pool")
        self._request_keys: dict[str, tuple[str, ...]] = {}
        self._demand_ranges: dict[str, tuple[int, int]] = {}
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._pending: OrderedDict[str, tuple[Any, set[str]]] = OrderedDict()
        self._consumed: set[tuple[str, str]] = set()
        self._consumed_requests: dict[str, set[str]] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="ec-store-prefetch"
        )
        self._closed = False
        self._counts = dict.fromkeys(
            (
                "submitted",
                "reclaimed_for_demand",
                "window_updates",
                "deferred_checks",
                "refills",
                "pending_cancelled",
                "ready_hits",
                "joined_inflight",
                "demand_misses",
                "negative_hits",
                "discarded_ready",
                "released_after_copy",
                "released_on_finish",
                "released_unused",
                "capacity_skips",
                "completed",
                "misses",
                "cancelled",
                "peak_bytes",
            ),
            0,
        )

    @staticmethod
    def _size(spec: Any) -> int:
        return 24 + spec.output.nbytes

    def _occupied(self, entry: _Entry) -> int:
        # A confirmed miss has no payload to protect. Keep only its bounded,
        # request-scoped result until demand consumes it or the request finishes.
        if entry.future.done():
            if entry.future.cancelled():
                return 0
            # An exceptional GET retains its range until the fatal error is
            # surfaced by _prune/reset; accounting must never mark it reusable.
            if entry.future.exception() is None and not entry.future.result():
                return 0
        return self._size(entry.spec)

    def _prune(self) -> None:
        for key, entry in tuple(self._entries.items()):
            if not entry.future.done() or entry.users:
                continue
            if entry.future.cancelled():
                del self._entries[key]
            elif not entry.future.result() and entry.request_ids:
                continue
            elif not entry.request_ids:
                del self._entries[key]
                self._counts["released_on_finish"] += 1

    def _offset(self, size: int) -> int | None:
        ranges = [
            (entry.spec.offset, self._occupied(entry))
            for entry in self._entries.values()
            if self._occupied(entry)
        ]
        ranges.extend(self._demand_ranges.values())
        offset = self.start
        for begin, length in sorted(ranges):
            if offset + size <= begin:
                return offset
            offset = max(offset, begin + length)
        return offset if offset + size <= self.start + self.size else None

    def reserve_demand(self, load_id, spec):
        """Formal reads use any free range and may reclaim unused speculation."""
        with self._lock:
            if self._closed:
                return None
            self._prune()
            if load_id in self._demand_ranges:
                return replace(spec, offset=self._demand_ranges[load_id][0])
            size = self._size(spec)
            if size > self.size:
                return None
            offset = self._offset(size)
            if offset is None:
                for identifier, entry in tuple(self._entries.items()):
                    if entry.users:
                        continue
                    if not entry.future.done() and not entry.future.cancel():
                        continue  # native GET still owns this range
                    if not entry.future.cancelled():
                        entry.future.result()  # unsafe completion is fatal
                    del self._entries[identifier]
                    self._counts["reclaimed_for_demand"] += 1
                    offset = self._offset(size)
                    if offset is not None:
                        break
            if offset is None:
                return None
            self._demand_ranges[load_id] = offset, size
            self._update_peak()
            return replace(spec, offset=offset)

    def release_demand(self, load_id):
        with self._lock:
            self._demand_ranges.pop(load_id)
            self._pump_locked()

    def _update_peak(self):
        used = sum(self._occupied(entry) for entry in self._entries.values())
        used += sum(size for _, size in self._demand_ranges.values())
        self._counts["peak_bytes"] = max(self._counts["peak_bytes"], used)

    def submit(self, spec: Any) -> bool:
        with self._lock:
            return self._submit_locked(spec)

    def _submit_locked(self, spec: Any) -> bool:
        if self._closed:
            return False
        self._prune()
        existing = self._entries.get(spec.identifier)
        if (
            existing is not None
            and existing.future.done()
            and not existing.future.result()
            and spec.request_id not in existing.request_ids
        ):
            # A different request must retry: another Encoder may have
            # published this object since the earlier speculative miss.
            if existing.users:
                self._counts["capacity_skips"] += 1
                return False
            del self._entries[spec.identifier]
            existing = None
        if existing is not None:
            if existing.spec.output != spec.output:
                raise ValueError("Conflicting Store prefetch tensor specification")
            existing.request_ids.add(spec.request_id)
            self._entries.move_to_end(spec.identifier)
            return True
        size = self._size(spec)
        if (
            size > self.byte_limit
            or sum(self._occupied(entry) for entry in self._entries.values()) + size
            > self.byte_limit
        ):
            self._counts["capacity_skips"] += 1
            return False
        offset = self._offset(size)
        if offset is None or (
            self.max_items is not None and len(self._entries) >= self.max_items
        ):
            self._counts["capacity_skips"] += 1
            return False
        spec = replace(spec, offset=offset)
        future = self._executor.submit(self._run, spec)
        self._entries[spec.identifier] = _Entry(spec, future, {spec.request_id})
        self._counts["submitted"] += 1
        self._update_peak()
        return True

    def update_window(self, specs: list[Any]) -> None:
        """Replace a bounded descriptor window; no network I/O on this thread."""
        with self._lock:
            if self._closed:
                return
            self._counts["window_updates"] += 1
            if self.max_items is not None and len(specs) > self.max_items:
                raise ValueError("Store prefetch candidate window exceeds item limit")
            pairs = {(spec.request_id, spec.identifier) for spec in specs}
            self._consumed.intersection_update(pairs)
            desired: OrderedDict[str, tuple[Any, set[str]]] = OrderedDict()
            for spec in specs:
                if (spec.request_id, spec.identifier) in self._consumed:
                    continue
                if self._size(spec) > self.byte_limit:
                    continue
                if spec.identifier in desired:
                    previous, requests = desired[spec.identifier]
                    if previous.output != spec.output:
                        raise ValueError(
                            "Conflicting Store prefetch tensor specification"
                        )
                    requests.add(spec.request_id)
                else:
                    desired[spec.identifier] = (spec, {spec.request_id})
            self._prune()
            for identifier, entry in tuple(self._entries.items()):
                wanted = desired.get(identifier)
                previous_requests = set(entry.request_ids)
                entry.request_ids.intersection_update(wanted[1] if wanted else ())
                if wanted is None:
                    continue
                spec, requests = wanted
                if spec.output != entry.spec.output:
                    raise ValueError("Conflicting Store prefetch tensor specification")
                if (
                    entry.future.done()
                    and not entry.future.result()
                    and requests - previous_requests
                ):
                    # A later request retries a completed miss. A borrowed
                    # result remains protected until its demand poll finishes.
                    if not entry.users:
                        del self._entries[identifier]
                    continue
                entry.request_ids.update(requests)
                desired.pop(identifier)
            self._pending = desired
            self._prune()
            self._pump_locked()

    def enqueue_request(self, request_id, outputs, skip_identifiers=()):
        """Append new requirements once; the pending FIFO outlives notifications."""
        with self._lock:
            if request_id in self._request_keys:
                return
            self._prune()
            self._request_keys[request_id] = tuple(outputs)
            for identifier, output in outputs.items():
                if (request_id, identifier) in self._consumed:
                    # Formal demand already took over, even if its GET finished.
                    continue
                if identifier in skip_identifiers:
                    self._mark_consumed(request_id, identifier)
                    continue
                from .loading import StoreLoadSpec

                spec = StoreLoadSpec(identifier, output, -1, request_id)
                if self._size(spec) > self.byte_limit:
                    continue
                existing = self._entries.get(identifier)
                if existing is not None:
                    if existing.spec.output != output:
                        raise ValueError("Conflicting Store prefetch specification")
                    if (
                        existing.future.done()
                        and not existing.future.result()
                        and request_id not in existing.request_ids
                    ):
                        if not existing.users:
                            del self._entries[identifier]
                        else:
                            existing = None  # append a retry after the old lease
                    else:
                        existing.request_ids.add(request_id)
                        continue
                if identifier in self._pending:
                    previous, requests = self._pending[identifier]
                    if previous.output != output:
                        raise ValueError("Conflicting Store prefetch specification")
                    requests.add(request_id)
                else:
                    self._pending[identifier] = spec, {request_id}
            self._pump_locked()

    def cancel_request(self, request_id):
        with self._lock:
            for identifier in self._consumed_requests.pop(request_id, ()):
                self._consumed.discard((request_id, identifier))
            for identifier in self._request_keys.pop(request_id, ()):
                pending = self._pending.get(identifier)
                if pending is not None:
                    pending[1].discard(request_id)
                    if not pending[1]:
                        del self._pending[identifier]
                        self._counts["pending_cancelled"] += 1
                entry = self._entries.get(identifier)
                if entry is not None:
                    entry.request_ids.discard(request_id)
                    if (
                        not entry.request_ids
                        and not entry.users
                        and entry.future.cancel()
                    ):
                        self._counts["cancelled"] += 1
            self._prune()
            self._pump_locked()

    def prioritize_requests(self, request_ids):
        with self._lock:
            keys = []
            for request_id in request_ids:
                for identifier in self._request_keys.get(request_id, ()):
                    if identifier in self._pending:
                        keys.append(identifier)
            for identifier in reversed(keys):
                self._pending.move_to_end(identifier, last=False)
            self._pump_locked()

    def _pump_locked(self) -> None:
        if self._closed:
            return
        # Inspect only the queue head and accepted items, never copy/scan the
        # whole pending queue whenever a single CPU range becomes available.
        while self._pending:
            identifier, (spec, requests) = next(iter(self._pending.items()))
            if identifier in self._entries:
                break
            self._counts["deferred_checks"] += 1
            if not self._submit_locked(spec):
                break
            self._entries[identifier].request_ids.update(requests)
            del self._pending[identifier]
            self._counts["refills"] += 1

    def discard_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    def _run(self, spec: Any) -> bool:
        result = self._read(spec)
        with self._lock:
            self._counts["completed" if result else "misses"] += 1
        return result

    def _mark_consumed(self, request_id, identifier):
        self._consumed.add((request_id, identifier))
        self._consumed_requests.setdefault(request_id, set()).add(identifier)

    def consume_completed_misses(self, request_id, expected):
        """Consume an entirely negative request group without borrowing buffers.

        Partial groups retain normal group reservation and mixed-hit semantics.
        Never reuse a negative result for a request that did not issue that GET.
        """
        if not expected:
            return False
        with self._lock:
            for identifier, output in expected.items():
                entry = self._entries.get(identifier)
                if (
                    entry is None
                    or request_id not in entry.request_ids
                    or entry.users
                    or not entry.future.done()
                    or entry.future.cancelled()
                ):
                    return False
                if entry.spec.output != output:
                    raise ValueError("Conflicting Store prefetch tensor specification")
                if entry.future.result():
                    return False
            for identifier in expected:
                self._mark_consumed(request_id, identifier)
                self._entries[identifier].request_ids.discard(request_id)
            self._prune()
            self._pump_locked()
            return True

    def acquire(self, spec: Any) -> tuple[Any, Future[bool]] | None:
        with self._lock:
            self._prune()
            self._mark_consumed(spec.request_id, spec.identifier)
            pending = self._pending.get(spec.identifier)
            if pending is not None:
                for request_id in pending[1]:
                    self._mark_consumed(request_id, spec.identifier)
                del self._pending[spec.identifier]
            entry = self._entries.get(spec.identifier)
            if entry is None or (
                entry.future.done()
                and not entry.future.result()
                and spec.request_id not in entry.request_ids
            ):
                self._counts["demand_misses"] += 1
                return None
            if entry.spec.output != spec.output:
                raise ValueError("Conflicting Store prefetch tensor specification")
            for request_id in entry.request_ids:
                self._mark_consumed(request_id, spec.identifier)
            entry.users += 1
            self._entries.move_to_end(spec.identifier)
            self._counts[
                ("ready_hits" if entry.future.result() else "negative_hits")
                if entry.future.done()
                else "joined_inflight"
            ] += 1
            return replace(spec, offset=entry.spec.offset), entry.future

    def release(self, identifier: str, *, copied: bool = False) -> None:
        with self._lock:
            entry = self._entries[identifier]
            if entry.users <= 0:
                raise RuntimeError("Store prefetch lease released twice")
            if not entry.future.done():
                raise RuntimeError("Release while Store prefetch GET is still running")
            entry.users -= 1
            if not entry.users:
                # All copies using these bytes are confirmed complete. This is
                # a one-use staging buffer, not a reusable embedding cache.
                # Propagate an uncertain-I/O exception before relinquishing bytes.
                if not entry.future.cancelled():
                    entry.future.result()
                del self._entries[identifier]
                self._counts[
                    "released_after_copy" if copied else "released_unused"
                ] += 1
            self._prune()
            self._pump_locked()

    def release_request(self, request_id: str, *, refill: bool = True) -> None:
        with self._lock:
            self._consumed = {pair for pair in self._consumed if pair[0] != request_id}
            self._consumed_requests.pop(request_id, None)
            for identifier, (_, requests) in tuple(self._pending.items()):
                requests.discard(request_id)
                if not requests:
                    del self._pending[identifier]
                    self._counts["pending_cancelled"] += 1
            for entry in self._entries.values():
                entry.request_ids.discard(request_id)
                if not entry.request_ids and not entry.users and entry.future.cancel():
                    self._counts["cancelled"] += 1
            self._prune()
            if refill:
                self._pump_locked()

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            return {
                **self._counts,
                "active_reads": sum(
                    not e.future.done() for e in self._entries.values()
                ),
                "active_unleased_reads": sum(
                    not e.future.done() and not e.users for e in self._entries.values()
                ),
                "buffered_items": sum(
                    self._occupied(e) > 0 for e in self._entries.values()
                ),
                "tracked_items": len(self._entries),
                "pending_items": len(self._pending),
                "pending_bytes": sum(
                    self._size(spec) for spec, _ in self._pending.values()
                ),
                "retained_bytes": sum(self._occupied(e) for e in self._entries.values())
                + sum(size for _, size in self._demand_ranges.values()),
                "prefetch_bytes": sum(
                    self._occupied(e) for e in self._entries.values()
                ),
                "demand_bytes": sum(size for _, size in self._demand_ranges.values()),
                "demand_items": len(self._demand_ranges),
                "prefetch_capacity_bytes": self.byte_limit,
                "leased_items": sum(e.users > 0 for e in self._entries.values()),
                "capacity_bytes": self.size,
            }

    def reset(self) -> None:
        # Called only after demand GET/H2D has drained; never free an active writer.
        with self._lock:
            self._pending.clear()
            self._request_keys.clear()
            self._consumed.clear()
            self._consumed_requests.clear()
            futures = [e.future for e in self._entries.values()]
            if self._demand_ranges or any(e.users for e in self._entries.values()):
                raise RuntimeError("Reset while Store prefetch ranges are borrowed")
        for future in futures:
            if not future.cancelled():
                future.result()
        with self._lock:
            self._entries.clear()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._pending.clear()
        self._executor.shutdown(wait=True)
        self.reset()
