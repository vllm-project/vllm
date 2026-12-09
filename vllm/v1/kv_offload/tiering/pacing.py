# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cascade pacing: background stores to storage tiers yield to reads.

Stores wait in a per-tier queue and go out in small slices while no promotion
or lookup waits on the tier, with a StoreWindow bounding the slices in flight. Past a
queue ceiling they stop yielding and catch up in larger stores. Queued keys
are claimed only when sent, so the primary tier can still evict them.
"""

import statistics
from collections import deque
from dataclasses import dataclass, field

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.tiering.base import JobId

# Store size while stores yield to reads, so a promotion that arrives waits
# behind at most this many keys.
STORE_SLICE_MAX_KEYS = 4

# Queued keys hold no primary pin and can be evicted before they are stored,
# so stores stop yielding past this fraction of primary chunks queued, and
# never below STORE_YIELD_MIN_QUEUED_KEYS.
STORE_YIELD_MAX_QUEUED_FRAC = 0.1
STORE_YIELD_MIN_QUEUED_KEYS = 32

# Keys per store once stores stop yielding.
STORE_CATCH_UP_MAX_KEYS = 32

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
    """How many store slices one storage tier may have in flight while stores
    yield to reads.

    Each round of full-window slices measures throughput. The limit doubles
    while that gains at least ``STORE_WINDOW_GROW_GAIN`` (tiers bound by round
    trips, such as object stores), reverts and holds after a probe that does
    not, and halves after rounds congested against the settled baseline.
    After the tier goes idle, one slice goes out until a store finishes, so a
    read arriving with a new burst waits behind one slice, not a window.
    """

    def __init__(self) -> None:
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
        if in_flight == 0:
            self._refilling = False

    def on_slice_done(
        self, elapsed_s: float, size_bytes: int, sent_in_flight: int
    ) -> None:
        """Record a finished slice of ``STORE_SLICE_MAX_KEYS`` keys.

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
                if self._slow_start and self.limit < STORE_WINDOW_MAX_SLICES:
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
        at ``limit``, rounded up so one fast round among few is not the
        baseline."""
        ordered = sorted(self._slot_history)
        return ordered[(len(ordered) + 2) // 4]

    def _start_probe(self) -> None:
        """Double ``limit`` to probe for more throughput, or end slow start at
        the cap."""
        if self.limit < STORE_WINDOW_MAX_SLICES:
            self._prev_limit = self.limit
            self.limit = min(STORE_WINDOW_MAX_SLICES, 2 * self.limit)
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


@dataclass
class QueuedCascade:
    req_context: ReqContext
    # Keys awaiting submission, each with the primary chunk it holds, if any.
    entries: list[tuple[OffloadKey, ChunkStatus | None]]


@dataclass
class InFlightCascade:
    num_keys: int
    submitted_at: float
    catch_up: bool
    # Slices in flight once this one went out, if it feeds StoreWindow.
    sent_in_flight: int | None = None


@dataclass
class TierPace:
    queue: deque[QueuedCascade] = field(default_factory=deque)
    queued_keys: int = 0
    inflight: dict[JobId, InFlightCascade] = field(default_factory=dict)
    window: StoreWindow = field(default_factory=StoreWindow)

    def reset_queued(self) -> None:
        """Drop unsubmitted cascades on cache reset."""
        self.queue.clear()
        self.queued_keys = 0
