# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AsyncLookupManager: per-tier async lookup manager for secondary tier
existence checks.

Each secondary tier that wants non-blocking lookups composes its own
AsyncLookupManager instance internally.  The manager maintains lookup
state and uses a background thread to execute batch_lookup() calls.

Locking design
--------------
There is no explicit lock.  Thread safety is achieved by ownership:

* _lookup_state, _req_keys, and _lookup_batch are owned by whichever thread
  holds the OffloadingManager lock.  lookup(), flush(), cleanup(), and reset()
  access them directly.  That is usually the scheduler thread, but a tier reached
  through ParentManager -- a peer lookup fanning out from another tier, say --
  can arrive on the tiering manager's tier-poll thread instead.  Both hold
  the manager lock, so the accesses stay serialized.

* _lookup_queue is written by the scheduler (flush → put_nowait, one item
  per step) and read by the background thread (get).  reset() also empties
  it under the manager lock.  queue.SimpleQueue is thread-safe.

* _pending_results is written by the background thread (put) and read by
  the scheduler (get_nowait inside drain_results).  queue.SimpleQueue is
  thread-safe by design.

lookup() accumulates new keys in _lookup_batch without touching the queue.
flush() is called once per step from the tier's on_schedule_end(), posting
the entire batch as a single queue item so the background thread sees one
batch per step.
Results are drained on the first lookup after each flush, at flush(), and
after worker shutdown. In-flight lookups with no remaining request references
are retained until drained or reset, allowing new requests to share
the same probe; a successful store drops such an orphan instead (see
mark_present()).

Hung storage
------------
A probe on storage that stops responding blocks the worker, and every later
batch queues behind it. A tier that passes a HangWatchdog has drain_results()
report to it; once the watchdog declares the storage stalled, lookup() answers
every key as a miss without consulting the worker again.
"""

import queue
import threading
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.hang_watchdog import HangWatchdog

logger = init_logger(__name__)


class LookupPhase(Enum):
    """Lifecycle phase of a lookup probe."""

    PENDING = auto()  # Accumulated in _lookup_batch, but not yet submitted.
    IN_FLIGHT = auto()  # Submitted to the worker, but not yet resolved.
    RESOLVED = auto()  # A final verdict has been applied to the state.


@dataclass(slots=True)
class LookupState:
    generation: int
    phase: LookupPhase = LookupPhase.PENDING
    # None while pending/in flight; True if the key is known to exist (a probe
    # found it, or this instance stored it); False if absent or explicitly
    # marked missing after a failed load.
    result: bool | None = None
    request_ids: set[str] = field(default_factory=set)  # requests asking for the lookup


class AsyncLookupManager(ABC):
    """Per-tier async lookup manager for secondary tier existence checks.

    Each secondary tier that wants non-blocking lookups composes its own
    AsyncLookupManager instance internally. The manager maintains lookup
    state (cache, queue) and uses a background thread to execute the actual
    batch_lookup() calls.

    Subclasses implement only batch_lookup() — all queue management,
    state tracking, and result delivery is provided by this base class.

    The owning tier delegates its lookup(), on_schedule_end(), and
    on_request_finished() to this manager:
      - lookup() → drain_results() + lookup state check
      - on_schedule_end() → flush()
      - on_request_finished() → cleanup()
    """

    def __init__(
        self,
        tier_type: str,
        hang_watchdog: HangWatchdog | None = None,
    ) -> None:
        """Args:
        tier_type: Tier type identifier, used in thread and log names.
        hang_watchdog: Decides whether the storage behind batch_lookup() has
            stalled. None waits for every probe indefinitely.

        """
        self._tier_type = tier_type
        self._hang_watchdog = hang_watchdog
        # Keys posted to the worker whose results are not drained yet.
        self._num_in_flight = 0

        # key → LookupState; scheduler-owned, no lock needed.
        self._lookup_state: dict[OffloadKey, LookupState] = {}
        # req_id → keys looked up by that request (reverse index for cleanup).
        self._req_keys: dict[str, set[OffloadKey]] = {}
        # Results from an older state must not be applied after cleanup removes
        # and recreates a key.
        self._next_generation = 0

        # Accumulates (key, req_context, generation) triples during lookup().
        # Flushed as one queue item per step by flush().
        self._lookup_batch: list[tuple[OffloadKey, ReqContext, int]] = []

        # Scheduler → worker: one full step's batch per item.
        # None is used as a shutdown sentinel.
        self._lookup_queue: queue.SimpleQueue[
            list[tuple[OffloadKey, ReqContext, int]] | None
        ] = queue.SimpleQueue()

        # Worker → scheduler: completed request-group result batches.
        # Each item is a list of (key, generation) pairs and the parallel hits.
        # SimpleQueue is explicitly thread-safe for one writer / one reader.
        self._pending_results: queue.SimpleQueue[
            tuple[list[tuple[OffloadKey, int]], list[bool]]
        ] = queue.SimpleQueue()
        self._need_to_drain: bool = False

        self._thread = threading.Thread(
            target=self._worker,
            name=f"vllm_offloading_lookup_{tier_type}",
            daemon=True,
        )
        self._thread.start()

    @abstractmethod
    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        """Check whether a batch of blocks exist in this tier.

        Called from the worker thread — must be synchronous and must not
        touch the primary tier or scheduler state.

        Returns a list parallel to keys: True if present, False if not.
        Any other length is a tier bug and fails the engine.
        """
        ...

    # ------------------------------------------------------------------
    # Scheduler-thread API
    # ------------------------------------------------------------------

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        """Non-blocking lookup called from the scheduler thread.

        Returns:
            True  — block is present in this tier.
            False — block is not present in this tier.
            None  — result not yet available; retry next step.

        """
        if self._hang_watchdog is not None and self._hang_watchdog.stalled:
            # Also answers the retries of keys still in flight.
            return False
        if self._need_to_drain:
            self.drain_results()
            self._need_to_drain = False
        req_id = req_context.req_id
        state = self._lookup_state.get(key)
        if state is None:
            state = LookupState(generation=self._next_generation)
            self._next_generation += 1
            self._lookup_state[key] = state
            self._lookup_batch.append((key, req_context, state.generation))
        state.request_ids.add(req_id)
        self._req_keys.setdefault(req_id, set()).add(key)
        return state.result

    def flush(self) -> None:
        """Post this step's accumulated keys to the worker thread.

        Called once per step from on_schedule_end() after all lookup() calls
        are done. The worker receives the full batch and processes it during
        the model-execution window, maximising time available before the next
        step's drain_results(). Also drains completed lookups when there
        are no new keys to submit.
        """
        self.drain_results()
        self._need_to_drain = True
        batch = self._lookup_batch
        self._lookup_batch = []
        in_flight_batch = []
        for key, req_context, generation in batch:
            state = self._lookup_state.get(key)
            if state is None or state.generation != generation:
                continue
            assert state.phase is LookupPhase.PENDING
            state.phase = LookupPhase.IN_FLIGHT
            in_flight_batch.append((key, req_context, generation))
        if in_flight_batch:
            self._num_in_flight += len(in_flight_batch)
            self._lookup_queue.put(in_flight_batch)

    def drain_results(self) -> None:
        """Apply pending worker results to _lookup_state.

        Called from lookup(), flush(), and shutdown() on the scheduler thread.
        """
        num_drained = 0
        while True:
            try:
                entries, hits = self._pending_results.get_nowait()
            except queue.Empty:
                break
            num_drained += len(entries)
            # Checked here because an assertion in the worker thread would only
            # kill that thread and leave its lookups in flight forever.
            assert len(hits) == len(entries), (
                f"batch_lookup on tier {self._tier_type} returned {len(hits)} "
                f"results for {len(entries)} keys"
            )
            for (key, generation), result in zip(entries, hits):
                state = self._lookup_state.get(key)
                if state is None or state.generation != generation:
                    continue
                if not state.request_ids:
                    del self._lookup_state[key]
                    continue
                assert state.phase is LookupPhase.IN_FLIGHT
                # Each lookup generation is enqueued exactly once. A matching
                # generation must not receive a second result; stale
                # generations were discarded above.
                assert state.result is None, (
                    "cached key received a second lookup result; the "
                    "enqueue-once invariant is broken and could reopen the "
                    "failed-load livelock"
                )
                state.result = result
                state.phase = LookupPhase.RESOLVED
        self._num_in_flight -= num_drained
        if self._hang_watchdog is not None:
            self._hang_watchdog.observe_drain(
                "lookups", num_drained, self._num_in_flight
            )

    def mark_miss(self, keys: Collection[OffloadKey]) -> None:
        """Force the cached verdict for `keys` to False after a failed load, so
        the scheduler stops re-issuing the doomed promotion (livelock, #49176).
        Keys with no cached entry are skipped, and so are keys whose entry is
        a newer probe still PENDING or IN_FLIGHT: its own result will land,
        and forcing it to RESOLVED here would trip the phase asserts in
        flush() / drain_results() on the scheduler thread."""
        for key in keys:
            state = self._lookup_state.get(key)
            if state is not None and state.phase is LookupPhase.RESOLVED:
                state.result = False

    def mark_present(self, keys: Collection[OffloadKey]) -> None:
        """Record that keys were successfully stored to this tier.

        Unlike mark_miss(), which leaves a newer probe alone (#59096), a store
        completion is newer information than any probe started before it, so
        this supersedes them: advancing the generation makes a stale pending
        batch entry fail flush()'s generation check and a stale in-flight
        result fail drain_results()'s, before either phase assert is reached.

        Keys with no cached entry are skipped, since a verdict with no owning
        request could never be reclaimed. An in-flight entry whose requests all
        finished is dropped; cleanup() already removed the reverse-index
        entries, so its late result is simply ignored.
        """
        for key in keys:
            state = self._lookup_state.get(key)
            if state is None or state.result is True:
                continue
            if not state.request_ids:
                del self._lookup_state[key]
                continue
            # Generations are opaque identity tokens compared for equality
            # only, so bumping one key cannot affect another key's results.
            state.generation = self._next_generation
            self._next_generation += 1
            state.result = True
            state.phase = LookupPhase.RESOLVED

    def cleanup(self, req_id: str) -> None:
        """Release request references, retaining in-flight lookups.

        Called from the tier's on_request_finished(). Uses the reverse
        index to visit only keys associated with this request.
        """
        for key in self._req_keys.pop(req_id, ()):
            state = self._lookup_state[key]
            state.request_ids.discard(req_id)
            if not state.request_ids and state.phase is not LookupPhase.IN_FLIGHT:
                del self._lookup_state[key]

    def reset(self) -> None:
        """Discard cached and outstanding probes without waiting for the worker."""
        # Keep generations increasing so late results cannot match new probes.
        self._lookup_state.clear()
        self._req_keys.clear()
        self._lookup_batch.clear()
        while True:
            try:
                self._lookup_queue.get_nowait()
            except queue.Empty:
                break

    def shutdown(self) -> None:
        """Stop the worker thread and drain completed lookups.

        With a HangWatchdog, a worker blocked in a probe is left behind once
        the watchdog gives up on it.
        """
        self._lookup_queue.put(None)  # unblock _worker from _lookup_queue.get()
        if self._hang_watchdog is None:
            self._thread.join()
        else:
            self._hang_watchdog.join([self._thread])
        self.drain_results()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            pending = self._lookup_queue.get()
            if pending is None:
                break

            # Group by req_id.
            batches: dict[str, tuple[ReqContext, list[tuple[OffloadKey, int]]]] = {}
            for key, req_context, generation in pending:
                req_id = req_context.req_id
                if req_id not in batches:
                    batches[req_id] = (req_context, [])
                batches[req_id][1].append((key, generation))

            if not batches:
                continue

            for req_context, entries in batches.values():
                keys = [key for key, _ in entries]
                try:
                    hits = list(self.batch_lookup(keys, req_context))
                except Exception as exc:
                    logger.warning(
                        "batch_lookup failed on tier %s for %d keys: %s",
                        self._tier_type,
                        len(keys),
                        exc,
                    )
                    hits = [False] * len(keys)

                # Post each completed request group before processing the next
                # group. The lists are not modified after they are enqueued.
                self._pending_results.put((entries, hits))
