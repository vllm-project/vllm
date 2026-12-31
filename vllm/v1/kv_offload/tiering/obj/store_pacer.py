# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pace object stores to give reads priority while limiting primary chunk usage."""

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.base import JobId, JobResult, TransferJob

_STORE_SLICE_MAX_KEYS = 4
_STORE_YIELD_MAX_STEPS = 4
_STORE_IDLE_SLICES = 2
_STORE_MAX_SLICES = 12
_STORE_CATCH_UP_HELD_FRAC = 0.3
_STORE_CATCH_UP_MIN_HELD_KEYS = 32


@dataclass(eq=False, slots=True)
class StoreSlice:
    """One transfer, identified by the slice itself until completion."""

    job: TransferJob
    keys: list[OffloadKey]
    chunk_ids: np.ndarray

    def __repr__(self) -> str:
        return f"StoreSlice(job_id={self.job.job_id}, keys={len(self.keys)})"


@dataclass(slots=True)
class _PacedJob:
    job: TransferJob
    keys: list[OffloadKey]
    next_key: int = 0
    slices_in_flight: int = 0
    success: bool = True
    transfer_time: float | None = 0.0

    @property
    def done(self) -> bool:
        return self.next_key == len(self.keys) and self.slices_in_flight == 0


class StorePacer:
    """Release slices at step end and report one result per original store.

    The primary pins all keys of a job until its last slice finishes, so even
    fully dispatched jobs count toward the catch-up thresholds.
    """

    def __init__(
        self,
        submit_slice: Callable[[StoreSlice], None],
        num_primary_chunks: int,
    ) -> None:
        assert num_primary_chunks >= 0
        self._submit_slice = submit_slice
        self._catch_up_keys = max(
            _STORE_CATCH_UP_MIN_HELD_KEYS,
            int(_STORE_CATCH_UP_HELD_FRAC * num_primary_chunks),
        )
        self._full_catch_up_keys = 2 * self._catch_up_keys
        self._held_keys = 0
        self._queue: deque[_PacedJob] = deque()
        self._in_flight: dict[StoreSlice, _PacedJob] = {}
        self._loads: set[JobId] = set()
        self._lookup_retried = False
        self._starved_steps = 0
        self._finished: list[JobResult] = []

    def submit_store(self, job: TransferJob) -> None:
        keys = list(job.keys)
        if not keys:
            self._finished.append(JobResult(job_id=job.job_id, success=True))
            return
        self._queue.append(_PacedJob(job, keys))
        self._held_keys += len(keys)

    def on_load_submitted(self, job_id: JobId) -> None:
        self._loads.add(job_id)

    def on_load_finished(self, job_id: JobId) -> None:
        self._loads.discard(job_id)

    def on_lookup_retry(self) -> None:
        self._lookup_retried = True

    def release_stores(self) -> None:
        """Call once per step after submitting loads and flushing lookups."""
        has_reads = bool(self._loads) or self._lookup_retried
        self._lookup_retried = False
        if not self._queue:
            return
        if not has_reads:
            self._starved_steps = 0
        elif self._held_keys <= self._catch_up_keys:
            self._starved_steps += 1

        floor = (
            int(self._starved_steps > _STORE_YIELD_MAX_STEPS)
            if has_reads
            else _STORE_IDLE_SLICES
        )
        cap = self._slice_cap(floor, has_reads)
        sync_failed = 0
        while self._queue and len(self._in_flight) + sync_failed < cap:
            in_flight = len(self._in_flight)
            self._send_slice()
            # A synchronous failure costs a slot and may release a whole job.
            if len(self._in_flight) == in_flight:
                sync_failed += 1
                cap = self._slice_cap(floor, has_reads)

    def _slice_cap(self, floor: int, has_reads: bool) -> int:
        held = self._held_keys
        if held >= self._full_catch_up_keys:
            return _STORE_MAX_SLICES
        if has_reads:
            start = self._catch_up_keys
            top = _STORE_MAX_SLICES // 2
        else:
            start = self._catch_up_keys // 2
            top = _STORE_MAX_SLICES
        if held <= start:
            return floor
        ramp = math.ceil(top * (held - start) / (self._full_catch_up_keys - start))
        return max(floor, ramp)

    def _advance(self, paced: _PacedJob, stop: int) -> None:
        assert self._queue[0] is paced
        paced.next_key = stop
        if stop == len(paced.keys):
            self._queue.popleft()
            if not self._queue:
                self._starved_steps = 0

    def _send_slice(self) -> None:
        paced = self._queue[0]
        start = paced.next_key
        stop = min(start + _STORE_SLICE_MAX_KEYS, len(paced.keys))
        store_slice = StoreSlice(
            paced.job, paced.keys[start:stop], paced.job.chunk_ids[start:stop]
        )
        self._advance(paced, stop)
        paced.slices_in_flight += 1
        self._in_flight[store_slice] = paced
        try:
            self._submit_slice(store_slice)
        except Exception:
            self.on_slice_finished(store_slice, False, None)
            raise

    def on_slice_finished(
        self, store_slice: StoreSlice, success: bool, transfer_time: float | None
    ) -> None:
        paced = self._in_flight.pop(store_slice)
        paced.slices_in_flight -= 1
        if not success:
            paced.success = False
            if paced.next_key < len(paced.keys):
                self._advance(paced, len(paced.keys))
        if transfer_time is None:
            paced.transfer_time = None
        elif paced.transfer_time is not None:
            paced.transfer_time += transfer_time
        if paced.done:
            self._finish(paced)

    def _finish(self, paced: _PacedJob) -> None:
        self._held_keys -= len(paced.keys)
        assert self._held_keys >= 0
        self._finished.append(
            JobResult(
                job_id=paced.job.job_id,
                success=paced.success,
                transfer_time=paced.transfer_time,
            )
        )

    def take_finished(self) -> Sequence[JobResult]:
        if not self._finished:
            return ()
        finished, self._finished = self._finished, []
        return finished

    def cancel_queued(self) -> None:
        """Fail unsent keys. Outstanding slices still gate job completion."""
        while self._queue:
            paced = self._queue[0]
            self._advance(paced, len(paced.keys))
            paced.success = False
            paced.transfer_time = None
            if paced.done:
                self._finish(paced)
        self._lookup_retried = False
        self._starved_steps = 0
