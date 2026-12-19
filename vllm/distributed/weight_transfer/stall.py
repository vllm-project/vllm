# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Progress-based stall detection for weight transfer waits."""

import math
import time
from collections.abc import Callable
from typing import Protocol

# Seconds without progress before a transfer fails. Shared by the backends that
# bound their waits by progress, so the knob means the same thing everywhere.
DEFAULT_STALL_TIMEOUT_S = 300.0
_POLL_S = 1e-3


class Pollable(Protocol):
    """A stream or event: `query()` is True once its work has completed."""

    def query(self) -> bool: ...


class WeightTransferStallError(TimeoutError):
    """A transfer wait saw no progress for `stall_timeout_s`.

    The peer most likely stopped mid-transfer. Device work this process
    enqueued for the transfer may still be outstanding, so the communicator is
    unusable and the process must not serve from or retry against the model
    until it is restarted.
    """


def validate_stall_timeout(stall_timeout_s: float) -> None:
    if not math.isfinite(stall_timeout_s) or stall_timeout_s <= 0:
        raise ValueError(
            f"stall_timeout_s must be finite and greater than zero, "
            f"got {stall_timeout_s!r}"
        )


class StallTracker:
    """Bounds each wait of one transfer by the time since its last progress.

    Every completed wait counts as progress (a packed buffer slot landed), so
    a transfer of any size passes as long as each slot completes within
    `stall_timeout_s`, and a dead peer is detected within one slot rather than
    one whole transfer.

    `peer_failed` returns the error of a peer that has already given up (for
    the trainer: the failed `update_weights` call); a wait raises it at once
    instead of waiting out the timeout.
    """

    def __init__(
        self,
        stall_timeout_s: float,
        peer_failed: Callable[[], BaseException | None] | None = None,
    ) -> None:
        validate_stall_timeout(stall_timeout_s)
        self.stall_timeout_s = stall_timeout_s
        self._peer_failed = peer_failed
        self._last_progress = time.monotonic()
        self.longest_gap_s = 0.0  # the longest time between progress points

    def wait(self, work: Pollable, what: str) -> None:
        """Wait for `work`; raise `WeightTransferStallError` if no progress
        was made for `stall_timeout_s`, or the peer's error once it fails."""
        while not work.query():
            if self._peer_failed is not None:
                err = self._peer_failed()
                if err is not None:
                    raise err
            stalled = time.monotonic() - self._last_progress
            if stalled >= self.stall_timeout_s:
                raise WeightTransferStallError(
                    f"weight transfer stalled: no progress for {stalled:.1f}s "
                    f"(stall_timeout_s={self.stall_timeout_s}) waiting for "
                    f"{what}; the peer most likely stopped mid-transfer. The "
                    "communicator is unusable and the process must be "
                    "restarted before it serves or receives weights again."
                )
            time.sleep(_POLL_S)
        now = time.monotonic()
        self.longest_gap_s = max(self.longest_gap_s, now - self._last_progress)
        self._last_progress = now
