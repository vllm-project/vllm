# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum, auto
from logging import getLogger

logger = getLogger(__name__)


class RealizedTauState(Enum):
    ACTIVE = auto()
    TRIPPED = auto()
    PROBING = auto()


class RealizedTauController:
    """Gate a scheduler's base K using batch-aggregate acceptance length."""

    def __init__(
        self,
        *,
        trip_threshold: float,
        recovery_threshold: float,
        min_sample_steps: int,
        probe_interval: int,
    ) -> None:
        self.state = RealizedTauState.ACTIVE
        self.epoch = 0
        self._trip_threshold = trip_threshold
        self._recovery_threshold = recovery_threshold
        self._window = min_sample_steps
        self._probe_interval = probe_interval
        self._decay = 1 - 2 / (min_sample_steps + 1)
        self._cooldown_steps = 0
        self._probe_attempts = 0
        self._probe_drafts = 0
        self._narrow_probes = 0
        self._confirming = False
        self._sample_steps = 0
        self._drafts = 0.0
        self._accepted = 0.0

    def select_k(self, base_k: int, *, drafts_needed: bool) -> int:
        if self.state == RealizedTauState.ACTIVE:
            return base_k
        if self.state == RealizedTauState.PROBING:
            return base_k if self._confirming else min(base_k, 1)
        if base_k == 0 or not drafts_needed:
            return 0
        if self._cooldown_steps:
            self._cooldown_steps -= 1
            return 0
        self.state = RealizedTauState.PROBING
        # First-token acceptance is only a lower bound on accepted length.
        # Periodically verify at base K even if the narrow screen keeps failing.
        self._confirming = self._narrow_probes == self._window
        self._narrow_probes = 0 if self._confirming else self._narrow_probes + 1
        self._log_transition(RealizedTauState.TRIPPED)
        return base_k if self._confirming else 1

    def observe(self, num_drafts: int, num_accepted: int) -> None:
        """Record a completed verification opportunity from the current epoch."""
        if self.state == RealizedTauState.TRIPPED:
            return
        if num_drafts > 0:
            # Decay the sums together so each request's verification contributes
            # equally within its batch, even when the batch size varies.
            self._drafts = self._decay * self._drafts + num_drafts
            self._accepted = self._decay * self._accepted + num_accepted
            self._sample_steps += 1

        if self.state == RealizedTauState.ACTIVE:
            if (
                num_drafts > 0
                and self._sample_steps >= self._window
                and 1 + self._accepted / self._drafts < self._trip_threshold
            ):
                self._trip()
            return

        self._probe_attempts += 1
        self._probe_drafts += num_drafts
        if (
            self._probe_drafts >= self._window
            and 1 + self._accepted / self._drafts < self._recovery_threshold
        ):
            self._trip()
        elif self._sample_steps >= self._window:
            if self._confirming:
                self.state = RealizedTauState.ACTIVE
                self._narrow_probes = 0
                self._log_transition(RealizedTauState.PROBING)
            else:
                self._confirming = True
                self._narrow_probes = 0
                logger.debug(
                    "RealizedTau confirming at base K epoch=%d", self.epoch + 1
                )
            # Outstanding results belong to the preceding probe or policy.
            self.epoch += 1
            self._reset_samples()
        elif self._probe_attempts >= 2 * self._window:
            self._trip()

    def _trip(self) -> None:
        previous = self.state
        if previous == RealizedTauState.ACTIVE:
            self._narrow_probes = 0
        self.state = RealizedTauState.TRIPPED
        self.epoch += 1
        self._log_transition(previous)
        # A large rejected probe can cover more than the minimum evidence in
        # one batch. Spread out those expensive samples, capped at twice P.
        excess_windows = max(0, self._probe_drafts // self._window - 1)
        self._cooldown_steps = self._probe_interval + min(
            self._probe_interval, excess_windows
        )
        self._reset_samples()

    def _reset_samples(self) -> None:
        self._probe_attempts = 0
        self._probe_drafts = 0
        self._sample_steps = 0
        self._drafts = 0.0
        self._accepted = 0.0

    def _log_transition(self, previous: RealizedTauState) -> None:
        logger.debug(
            "RealizedTau %s->%s epoch=%d smoothed_tau=%.6f "
            "sample_steps=%d probe_attempts=%d",
            previous.name,
            self.state.name,
            self.epoch,
            1 + self._accepted / self._drafts if self._drafts else float("nan"),
            self._sample_steps,
            self._probe_attempts,
        )
