# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pace stores in slices of up to four keys so reads can take priority.

StoreWindow probes write throughput to set normal concurrency; StorePacer
raises it to catch up when unfinished store jobs hold many primary chunks.
"""

import math
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.base import JobId, JobResult, TransferJob

# Limit the work a new promotion can find in each store slice.
STORE_SLICE_MAX_KEYS = 4

# Steps a non-empty queue may yield completely to reads.
STORE_YIELD_MAX_STEPS = 4

# Store jobs hold their primary chunks until all their slices finish. Stores
# start catching up during reads once they hold this fraction of primary chunks
# (at least STORE_CATCH_UP_MIN_HELD_KEYS), start at half of it when no read
# waits, and use every slice at twice it.
STORE_CATCH_UP_HELD_FRAC = 0.3
STORE_CATCH_UP_MIN_HELD_KEYS = 32

# Upper bound of StoreWindow.limit, in slices.
STORE_WINDOW_MAX_SLICES = 8

# Throughput gain a doubled StoreWindow probe must reach to stay at the new
# limit.
STORE_WINDOW_GROW_GAIN = 0.25

# Multiple of the settled limit's baseline time per byte counted as congested.
STORE_WINDOW_SHRINK_RATIO = 1.5

# Rounds StoreWindow waits after a shrink before probing again, doubled on
# each failed steady-state probe up to STORE_WINDOW_MAX_HOLD_ROUNDS.
STORE_WINDOW_HOLD_ROUNDS = 4
STORE_WINDOW_MAX_HOLD_ROUNDS = 64

# Steady-state congested rounds in a row before StoreWindow halves its limit.
STORE_WINDOW_SHRINK_ROUNDS = 2

# Rounds' worth of slices in a row that go out below a probed limit before the
# probe reverts, so bursts too short to fill the window do not keep it raised.
STORE_WINDOW_PROBE_MAX_UNFULL_ROUNDS = 2

# Fewest slices in one StoreWindow round, so one slow first store cannot
# decide a probe, and recent healthy rounds kept for the settled limit's
# baseline.
STORE_WINDOW_MIN_ROUND_SLICES = 4
STORE_WINDOW_BASE_HISTORY = 8


class StoreWindow:
    """How many store slices one storage tier may have in flight when no read
    is waiting.

    Each round of full-window slices measures throughput. The limit doubles
    while that gains at least `STORE_WINDOW_GROW_GAIN` (tiers bound by round
    trips, such as object stores), reverts and holds after a probe that does
    not, and halves after rounds congested against the settled baseline.
    After the tier goes idle, one slice goes out until a store finishes, so a
    read arriving with a new burst waits behind one slice, not a window.
    """

    def __init__(self, max_limit: int = STORE_WINDOW_MAX_SLICES) -> None:
        self.max_limit = max_limit
        self.limit = 1
        self._prev_limit = 1
        self._prev_tput = 0.0
        self._slot_history: deque[float] = deque(maxlen=STORE_WINDOW_BASE_HISTORY)
        self._round: list[float] = []
        # Slices in a row that went out below the limit during a probe.
        self._unfull_slices = 0
        self._refilling = False
        self._slow_start = True
        self._probing = False
        self._congested_rounds = 0
        self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
        self._hold_left = 0
        self._idle = False
        self._restarting = False

    @property
    def round_size(self) -> int:
        """Full-window slices needed to complete the current round."""
        return max(self.limit, STORE_WINDOW_MIN_ROUND_SLICES)

    @property
    def restarting(self) -> bool:
        """Whether the window is holding back to one slice after going idle."""
        return self._restarting

    def slices_allowed(self, in_flight: int) -> int:
        """Return how many slices may be in flight on the tier now.

        Args:
            in_flight: Store tasks in flight on the tier.

        """
        if in_flight == 0 and self._idle:
            self._restarting = True
            self._idle = False
        return 1 if self._restarting else self.limit

    def mark_idle(self) -> None:
        """Record that a submit round ended with no store in flight."""
        self._idle = True

    def on_store_done(self, in_flight: int) -> None:
        """Record that a store task on the tier finished.

        Args:
            in_flight: Store tasks still in flight on the tier.

        """
        self._restarting = False
        if in_flight == 0 and self._refilling:
            self._refilling = False
            self._round.clear()

    def on_slice_done(
        self, elapsed_s: float, size_bytes: int, sent_in_flight: int
    ) -> None:
        """Record a finished slice of `STORE_SLICE_MAX_KEYS` keys.

        Args:
            elapsed_s: Seconds from submit to completion.
            size_bytes: Bytes of the objects in the slice.
            sent_in_flight: Slices in flight on the tier once this one went
                out, itself included.

        """
        if size_bytes <= 0:
            return
        if sent_in_flight != self.limit:
            if self._probing:
                self._unfull_slices += 1
                if (
                    self._unfull_slices
                    >= STORE_WINDOW_PROBE_MAX_UNFULL_ROUNDS * self.round_size
                ):
                    self._fail_probe()
                    self._round = []
                    self._refilling = True
            return
        self._unfull_slices = 0
        self._round.append(elapsed_s / size_bytes)
        if len(self._round) < self.round_size:
            return

        round_s_per_byte = max(statistics.median_high(self._round), 1e-15)
        self._round = []
        if self._refilling:
            self._refilling = False
            return

        old_limit = self.limit
        tput = self.limit / round_s_per_byte
        if self._prev_tput == 0.0:
            self._prev_tput = tput
            self._slot_history.append(round_s_per_byte)
            self._start_probe()
        elif self._probing:
            if tput >= self._prev_tput * (1.0 + STORE_WINDOW_GROW_GAIN):
                self._prev_tput = tput
                self._slot_history.clear()
                self._slot_history.append(round_s_per_byte)
                self._congested_rounds = 0
                if self._slow_start and self.limit < self.max_limit:
                    self._start_probe()
                else:
                    self._probing = False
                    self._slow_start = False
                    self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
            else:
                self._fail_probe()
        elif not self._slot_history:
            # First judged round after a congestion shrink seeds the new limit.
            self._slot_history.append(round_s_per_byte)
            self._prev_tput = tput
            if self._hold_left > 0:
                self._hold_left -= 1
        else:
            if round_s_per_byte >= STORE_WINDOW_SHRINK_RATIO * self._slot_base_s():
                self._congested_rounds += 1
                if self._congested_rounds >= STORE_WINDOW_SHRINK_ROUNDS:
                    self.limit = max(1, self.limit // 2)
                    self._congested_rounds = 0
                    self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
                    self._hold_left = self._hold_rounds
                    self._slot_history.clear()
            else:
                self._congested_rounds = 0
                self._slot_history.append(round_s_per_byte)
                # The median, not the best rounds, so that a probe round is
                # compared with a typical round at the old limit.
                self._prev_tput = self.limit / statistics.median(self._slot_history)
                if self._hold_left > 0:
                    self._hold_left -= 1
                else:
                    self._start_probe()

        if self.limit != old_limit:
            self._refilling = True

    def _slot_base_s(self) -> float:
        """Time per byte at about the lower quartile of recent healthy rounds
        at `limit`, rounded up so one fast round among few is not the
        baseline."""
        ordered = sorted(self._slot_history)
        return ordered[(len(ordered) + 2) // 4]

    def _start_probe(self) -> None:
        """Double `limit` to probe for more throughput, or end slow start at
        the cap."""
        if self.limit < self.max_limit:
            self._prev_limit = self.limit
            self.limit = min(self.max_limit, 2 * self.limit)
            self._probing = True
            self._unfull_slices = 0
        else:
            self._probing = False
            self._slow_start = False

    def _fail_probe(self) -> None:
        """Revert a probe to the previous limit and hold before the next one,
        doubling the hold after a failed steady-state probe."""
        self.limit = self._prev_limit
        self._probing = False
        self._congested_rounds = 0
        if self._slow_start:
            self._slow_start = False
            self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
        else:
            self._hold_rounds = min(STORE_WINDOW_MAX_HOLD_ROUNDS, 2 * self._hold_rounds)
        self._hold_left = self._hold_rounds


@dataclass(eq=False, repr=False)
class StoreSlice:
    """Keys of one store job that the tier sends as one transfer."""

    job: TransferJob
    keys: list[OffloadKey]
    chunk_ids: np.ndarray

    def __repr__(self) -> str:
        return f"StoreSlice(job_id={self.job.job_id}, keys={len(self.keys)})"


@dataclass(eq=False)
class _PacedJob:
    job: TransferJob
    keys: list[OffloadKey]
    held_keys: int = 0
    released: bool = False
    # Index of the first key not yet sent in a slice.
    next_key: int = 0
    slices_in_flight: int = 0
    success: bool = True
    transfer_time: float | None = None
    transfer_bytes: int = 0
    finished_at: float | None = None

    @property
    def done(self) -> bool:
        return self.next_key == len(self.keys) and self.slices_in_flight == 0


@dataclass
class _SentSlice:
    paced: _PacedJob
    sent_at: float
    catch_up: bool
    # Slices in flight after the release that sent it, if it feeds StoreWindow.
    sent_in_flight: int | None = None


class StorePacer:
    """Queues a storage tier's store jobs and sends them back to it in slices,
    giving priority to loads and lookups waiting on the tier.

    The tier calls `submit_store()` instead of starting the transfer, reports
    reads that wait on the tier's workers, calls `release_stores()` from
    `on_schedule_end()`, and reports each finished slice. A tier whose slices
    finish mid-step may call `refill_stores()` then. A store job's result is
    returned by `take_finished()` once all its slices finish.
    """

    def __init__(
        self,
        submit_slice: Callable[[StoreSlice], None],
        num_primary_chunks: int,
        block_size_bytes: int,
        max_slices: int = STORE_WINDOW_MAX_SLICES,
        dedicated_readers: int = 0,
    ) -> None:
        """Args:
        submit_slice: Starts the tier's transfer of one slice.
        num_primary_chunks: Chunks in the primary tier.
        block_size_bytes: Bytes of one primary chunk.
        max_slices: Maximum slices in flight, reached when store jobs hold
            twice the catch-up threshold in primary chunks.
        dedicated_readers: Number of dedicated read workers, or zero for shared
            workers. With multiple readers, write concurrency rises linearly
            above half occupancy and reaches max_slices at full occupancy.

        """
        self._submit_slice = submit_slice
        self._block_size_bytes = block_size_bytes
        assert max_slices >= 1
        assert dedicated_readers >= 0
        self._max_slices = max_slices
        self._dedicated_readers = dedicated_readers
        self._catch_up_keys = max(
            STORE_CATCH_UP_MIN_HELD_KEYS,
            int(STORE_CATCH_UP_HELD_FRAC * num_primary_chunks),
        )
        self._full_catch_up_keys = 2 * self._catch_up_keys
        self._held_keys: int = 0
        self._queue: deque[_PacedJob] = deque()
        self._queued_keys: int = 0
        self._released_keys: int = 0
        # Count across jobs so a stream of single-key stores yields only once.
        self._starved_steps = 0
        self._in_flight: dict[StoreSlice, _SentSlice] = {}
        self._sending: StoreSlice | None = None
        # Load jobs submitted to the tier and not finished yet.
        self._loads: set[JobId] = set()
        # A lookup returned RETRY since the last release.
        self._lookup_retried = False
        self._finished: list[JobResult] = []
        self._window = StoreWindow(min(STORE_WINDOW_MAX_SLICES, max_slices))

    def submit_store(self, job: TransferJob) -> None:
        paced = _PacedJob(job, list(job.keys))
        if not paced.keys:
            self._finished.append(JobResult(job_id=job.job_id, success=True))
            return
        paced.held_keys = len(paced.keys)
        self._held_keys += paced.held_keys
        self._queue.append(paced)
        self._queued_keys += paced.held_keys

    def on_load_submitted(self, job_id: JobId) -> None:
        self._loads.add(job_id)

    def on_load_finished(self, job_id: JobId) -> None:
        self._loads.discard(job_id)

    def on_lookup_retry(self) -> None:
        """Report that a lookup on the tier returned RETRY: a read is waiting
        on it."""
        self._lookup_retried = True

    def release_stores(self) -> None:
        """Send as many queued slices as the tier's reads and the window allow.

        Call once per step, after the step's loads were submitted.
        """
        has_reads = bool(self._loads) or self._lookup_retried
        self._lookup_retried = False
        # Only the suffix submitted since the last schedule is unreleased.
        for paced in reversed(self._queue):
            if paced.released:
                break
            paced.released = True
        self._released_keys = self._queued_keys
        if not self._queue or not has_reads:
            self._starved_steps = 0
        elif self._held_keys <= self._catch_up_keys:
            self._starved_steps += 1
        self._release(has_reads, released_only=False)
        if not self._in_flight and not self._queue:
            self._window.mark_idle()

    def refill_stores(self) -> None:
        """Refill previously released jobs without advancing the yield."""
        has_reads = bool(self._loads) or self._lookup_retried
        self._release(has_reads, released_only=True)

    def _slice_cap(self, held: int, floor: int, has_reads: bool) -> int:
        """Return the slice cap, at least `floor`."""
        if held >= self._full_catch_up_keys:
            return self._max_slices

        if has_reads:
            start = self._catch_up_keys
            top = max(1, self._max_slices // 2)
        else:
            start = self._catch_up_keys // 2
            top = self._max_slices

        cap = floor
        if held > start:
            ramp = math.ceil(top * (held - start) / (self._full_catch_up_keys - start))
            cap = max(cap, ramp)

        if has_reads and self._dedicated_readers > 1:
            half = self._dedicated_readers // 2
            loads = len(self._loads)
            if loads >= self._dedicated_readers:
                return self._max_slices
            if loads > half:
                load_cap = math.ceil(
                    self._max_slices * (loads - half) / (self._dedicated_readers - half)
                )
                cap = max(cap, load_cap)
        return min(self._max_slices, cap)

    def _release(self, has_reads: bool, *, released_only: bool = False) -> None:
        newly_sent: list[_SentSlice] = []
        sync_failed = 0
        while self._queue and (not released_only or self._queue[0].released):
            # Mid-step refills cannot borrow pressure from unreleased jobs.
            withheld = self._queued_keys - self._released_keys if released_only else 0
            assert 0 <= withheld <= self._held_keys
            held = self._held_keys - withheld
            in_flight = len(self._in_flight)
            allowed = self._window.slices_allowed(in_flight)
            restarting = self._window.restarting
            floor = (
                int(self._starved_steps > STORE_YIELD_MAX_STEPS)
                if has_reads
                else allowed
            )
            cap = self._slice_cap(held, floor, has_reads)
            catching_up = held >= self._full_catch_up_keys or cap > floor
            if in_flight + sync_failed >= cap:
                break
            sent = self._send_slice(catching_up)
            if len(self._in_flight) == in_flight:
                sync_failed += 1
            elif not (catching_up or restarting or has_reads) and sent is not None:
                newly_sent.append(sent)
        # Catch-up slices share the tier, so slices sent beside them say
        # nothing about the window's own throughput.
        if newly_sent and not any(s.catch_up for s in self._in_flight.values()):
            for sent in newly_sent:
                sent.sent_in_flight = len(self._in_flight)

    def on_slice_finished(
        self,
        store_slice: StoreSlice,
        success: bool,
        transfer_time: float | None,
        transfer_bytes: int | None,
        finished_at: float | None = None,
    ) -> None:
        sent = self._in_flight.pop(store_slice)
        paced = sent.paced
        paced.slices_in_flight -= 1
        paced.success = paced.success and success
        if not success and paced.next_key < len(paced.keys):
            self._advance(paced, len(paced.keys))
        if transfer_time is not None:
            paced.transfer_time = (paced.transfer_time or 0.0) + transfer_time
        if finished_at is not None:
            paced.finished_at = (
                finished_at
                if paced.finished_at is None
                else max(paced.finished_at, finished_at)
            )
        expected_bytes = len(store_slice.keys) * self._block_size_bytes
        if transfer_bytes is None:
            transfer_bytes = expected_bytes
        paced.transfer_bytes += transfer_bytes
        if (
            success
            and sent.sent_in_flight is not None
            and transfer_bytes == expected_bytes
        ):
            done_at = finished_at if finished_at is not None else time.monotonic()
            self._window.on_slice_done(
                done_at - sent.sent_at, transfer_bytes, sent.sent_in_flight
            )
        # A rejected submission never ran, so it cannot end a restart.
        if success or self._sending is not store_slice:
            self._window.on_store_done(len(self._in_flight))
        if paced.done:
            self._finish(paced)

    def take_finished(self) -> list[JobResult]:
        """Return the results of store jobs whose slices have all finished."""
        finished, self._finished = self._finished, []
        return finished

    def cancel_queued(self) -> None:
        """Fail the unsent part of every queued store job and reset the window
        now; slices in flight no longer feed it."""
        for paced in self._queue:
            paced.next_key = len(paced.keys)
            paced.success = False
            if paced.done:
                self._finish(paced)
        self._queue.clear()
        self._queued_keys = 0
        self._released_keys = 0
        self._lookup_retried = False
        self._starved_steps = 0
        for sent in self._in_flight.values():
            sent.sent_in_flight = None
        self._window = StoreWindow(self._window.max_limit)

    def _advance(self, paced: _PacedJob, stop: int) -> None:
        """Remove sent or failed keys from the head of the queue."""
        assert self._queue[0] is paced
        count = stop - paced.next_key
        self._queued_keys -= count
        if paced.released:
            self._released_keys -= count
        paced.next_key = stop
        if stop == len(paced.keys):
            self._queue.popleft()
            if not self._queue:
                self._starved_steps = 0

    def _send_slice(self, catch_up: bool) -> _SentSlice | None:
        """Send the next slice of the oldest queued job, and return it if it
        is a full slice that may feed the window."""
        paced = self._queue[0]
        start = paced.next_key
        stop = min(start + STORE_SLICE_MAX_KEYS, len(paced.keys))
        self._advance(paced, stop)
        store_slice = StoreSlice(
            paced.job, paced.keys[start:stop], paced.job.chunk_ids[start:stop]
        )
        sent = _SentSlice(paced, time.monotonic(), catch_up)
        paced.slices_in_flight += 1
        self._in_flight[store_slice] = sent
        self._sending = store_slice
        try:
            self._submit_slice(store_slice)
        except Exception:
            self.on_slice_finished(store_slice, False, None, 0)
            raise
        finally:
            self._sending = None
        return sent if stop - start == STORE_SLICE_MAX_KEYS else None

    def _finish(self, paced: _PacedJob) -> None:
        self._held_keys -= paced.held_keys
        paced.held_keys = 0
        assert self._held_keys >= 0
        self._finished.append(
            JobResult(
                job_id=paced.job.job_id,
                success=paced.success,
                transfer_time=paced.transfer_time,
                transfer_bytes=paced.transfer_bytes,
                finished_at=paced.finished_at,
            )
        )
