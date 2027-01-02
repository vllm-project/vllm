# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod

from vllm.v1.kv_offload.base import Locality
from vllm.v1.kv_offload.tiering.io_errors import IOFailureKind


class BackpressurePolicy(ABC):
    """Decides what action to take when a detector signals pressure."""

    @abstractmethod
    def should_store(self, detector: BackpressureDetector) -> bool: ...

    @abstractmethod
    def on_store_skipped(self, num_blocks: int) -> None: ...

    @abstractmethod
    def pop_stores_dropped(self) -> tuple[int, int]:
        """Return and reset (stores_dropped, blocks_dropped)."""
        ...

    @abstractmethod
    def reset(self) -> None: ...


class DropAccountingPolicy(BackpressurePolicy):
    """Base policy that tracks dropped store/block counters.

    Subclasses implement `should_store`; the shared drop accounting
    (`on_store_skipped`/`pop_stores_dropped`/`reset`) lives here so
    every policy reports these counters identically. Subclasses that add
    their own state override `reset` and call `super().reset()`.
    """

    def __init__(self):
        self._stores_dropped: int = 0
        self._blocks_dropped: int = 0

    def on_store_skipped(self, num_blocks: int) -> None:
        self._stores_dropped += 1
        self._blocks_dropped += num_blocks

    def pop_stores_dropped(self) -> tuple[int, int]:
        stores, blocks = self._stores_dropped, self._blocks_dropped
        self._stores_dropped = 0
        self._blocks_dropped = 0
        return stores, blocks

    def reset(self) -> None:
        self._stores_dropped = 0
        self._blocks_dropped = 0


class DropStorePolicy(DropAccountingPolicy):
    """Silently drop stores to pressured tiers."""

    def should_store(self, detector) -> bool:
        return not detector.is_under_pressure()


class ThrottledDropPolicy(DropAccountingPolicy):
    """Drop stores proportionally to pressure severity.

    Instead of dropping all stores when pressure is detected, the drop
    rate scales with how far the EMA exceeds the high watermark::

        overshoot = (ema - high_water) / high_water
        drop_rate = min(1.0, overshoot / ramp_factor)

    With the default `ramp_factor=2.0`, stores ramp from 0% drop at
    the high watermark to 100% drop at 3x the high watermark.  This
    keeps secondary tiers populated under moderate pressure, reducing
    cache misses (and therefore recomputation / ITL regression) while
    still protecting TTFT under severe congestion.

    Accumulate `drop_rate` across store decisions. When the accumulator
    reaches one, drop the store and subtract one from the accumulator,
    carrying the remaining fraction into the next decision.
    """

    def __init__(self, ramp_factor: float = 2.0):
        """Initialize the drop accumulator and severity ramp."""
        super().__init__()
        self._drop_accumulator: float = 0.0
        self._ramp_factor = ramp_factor

    def should_store(self, detector: BackpressureDetector) -> bool:
        """Return whether to allow the store."""
        # Proportional throttling needs the EMA and high watermark, which
        # only the EMA detector exposes.
        assert isinstance(detector, EMABackpressureDetector), (
            "ThrottledDropPolicy requires an EMABackpressureDetector"
        )
        if not detector.is_under_pressure():
            return True
        ema = detector.store_latency_ema
        high = detector._high
        if high <= 0:
            return False
        overshoot = max(0.0, ema - high) / high
        drop_rate = min(1.0, overshoot / self._ramp_factor)
        if drop_rate <= 0:
            return True
        if drop_rate >= 1.0:
            return False
        self._drop_accumulator += drop_rate
        if self._drop_accumulator >= 1.0:
            self._drop_accumulator -= 1.0
            return False
        return True

    def reset(self) -> None:
        """Clear the drop accumulator and dropped store and block counts."""
        super().reset()
        self._drop_accumulator = 0.0


class BackpressureDetector(ABC):
    """Observes store completion signals and determines pressure state."""

    def __init__(
        self,
        policy: BackpressurePolicy | None = None,
    ):
        self._policy = policy or ThrottledDropPolicy()

    @property
    def policy(self) -> BackpressurePolicy:
        return self._policy

    @abstractmethod
    def on_store_completed(self, elapsed_s: float, num_bytes: int) -> None: ...

    def on_store_failed(self, kind: IOFailureKind = IOFailureKind.UNKNOWN) -> None:
        """Observe a store job that completed with `success=False`, failing
        for the reason `kind` the tier reported.

        Ignored by default; detectors may treat failures as pressure.
        """
        return

    @abstractmethod
    def is_under_pressure(self) -> bool: ...

    @abstractmethod
    def reset(self) -> None: ...

    def update(self, elapsed_s: float, num_bytes: int) -> None:
        """Update pressure state from a completed store job.

        Args:
            elapsed_s: Seconds from the job's submission until it finished.
            num_bytes: Total bytes written (num_blocks * block_size_bytes).

        """
        if num_bytes <= 0:
            return
        self.on_store_completed(elapsed_s, num_bytes)

    def should_store(self, num_blocks: int) -> bool:
        """Check policy and record skip if rejected."""
        if not self._policy.should_store(self):
            self._policy.on_store_skipped(num_blocks)
            return False
        return True

    @classmethod
    def default_config(
        cls, tier_type: str, *, locality: Locality | None = None
    ) -> dict | None:
        """Return default constructor kwargs for `tier_type`, or None.

        Args:
            tier_type: The tier's backpressure profile (e.g. `"fs"`, `"obj"`),
                or its configured type if it has no profile.
            locality: Optional locality hint from the tier config.
                When `Locality.REMOTE`, tiers that would normally get
                local-storage watermarks (e.g. `"fs"`) receive network
                watermarks instead.

        """
        return None

    @property
    def stats(self) -> dict[str, float]:
        return {}


class EMABackpressureDetector(BackpressureDetector):
    """EMA of store latency normalized by transfer size.

    The EMA tracks seconds per megabyte (s/MiB) so that the metric is
    comparable regardless of how many blocks are in a job or how large
    each block is.  Water marks are in the same unit.

    Default water marks are derived from fio benchmarks on the WDC H100
    cluster.  Two presets are provided:

      LOCAL (NVMe/SSD): NVMe sustains ~5 GB/s writes.
        high=0.005 s/MiB (~200 MB/s) catches severe congestion;
        low=0.001 s/MiB (~1 GB/s) requires meaningful recovery.

      NETWORK (CephFS, object store, `obj`tiers, or any tier
        with `"locality": "REMOTE"`): CephFS sustains ~1.5 GB/s.
        high=0.020 s/MiB (~50 MB/s); low=0.005 s/MiB (~200 MB/s).

    `obj` tiers get NETWORK defaults automatically. An
    `fs` tier defaults to LOCAL (appropriate for NVMe/SSD); set
    `"locality": "REMOTE"` in the tier config for network-backed
    filesystems like CephFS.
    """

    _MIB = 1 << 20

    # EMA smoothing factor: higher values (→1) react faster to latency
    # spikes but are noisier; lower values (→0) smooth more but lag.
    DEFAULT_ALPHA = 0.15

    # Number of store completions to collect before seeding the EMA.
    # During warmup, pressure is never signalled; the EMA is initialized
    # to the mean of the warmup samples to avoid cold-start false positives.
    DEFAULT_WARMUP_COMPLETIONS = 10

    # When under pressure and no completions arrive, the EMA decays
    # toward zero so the detector can eventually recover.  The half-life
    # controls how quickly: after this many seconds of silence the EMA
    # halves.  With a 2 s half-life and high_water=0.005, an EMA frozen
    # at 0.010 reaches low_water=0.001 in ~6.6 s.
    DEFAULT_DECAY_HALF_LIFE_S = 2.0

    # After pressure clears, stores are throttled to 50% for this many
    # seconds to prevent a burst of stores from re-overwhelming the tier.
    DEFAULT_COOLDOWN_S = 1.0

    # Number of consecutive sub-low-watermark completions before the
    # detector enters a "healthy" fast-path that bypasses policy checks.
    _HEALTHY_THRESHOLD = 10

    # Consecutive failed stores that put a storage tier under pressure
    # (e.g. ENOSPC/EDQUOT on a full filesystem). Not applied to tiers such
    # as p2p, whose store failures are per-request rather than tier health.
    DEFAULT_FAILURE_THRESHOLD = 3

    # Transient store failures (e.g. EMFILE) ignored since the last
    # successful store; further ones count toward the failure threshold, so
    # a tier whose stores keep failing is throttled instead of failing them
    # one by one. The allowance counts failures, not time: a burst that fails
    # more stores than this trips pressure however short it is.
    DEFAULT_TRANSIENT_FAILURES_IGNORED = 10

    # Failure-induced pressure raises the EMA to this multiple of the high
    # water mark, enough for ThrottledDropPolicy (ramp_factor=2.0) to drop
    # every store until idle decay lets a probe store through.
    _FAILURE_EMA_FACTOR = 4.0

    LOCAL_HIGH_WATER_S = 0.010
    LOCAL_LOW_WATER_S = 0.002

    NETWORK_HIGH_WATER_S = 0.050
    NETWORK_LOW_WATER_S = 0.010

    _NETWORK_TIER_TYPES = frozenset({"obj"})
    _STORAGE_TIER_TYPES = frozenset({"fs", "obj"})

    @classmethod
    def default_config(
        cls, tier_type: str, *, locality: Locality | None = None
    ) -> dict:
        if locality is Locality.REMOTE or tier_type in cls._NETWORK_TIER_TYPES:
            config: dict = {
                "high_water_s": cls.NETWORK_HIGH_WATER_S,
                "low_water_s": cls.NETWORK_LOW_WATER_S,
            }
        else:
            config = {
                "high_water_s": cls.LOCAL_HIGH_WATER_S,
                "low_water_s": cls.LOCAL_LOW_WATER_S,
            }
        if tier_type in cls._STORAGE_TIER_TYPES:
            config["failure_threshold"] = cls.DEFAULT_FAILURE_THRESHOLD
        return config

    def __init__(
        self,
        high_water_s: float,
        low_water_s: float,
        alpha: float = DEFAULT_ALPHA,
        warmup_completions: int = DEFAULT_WARMUP_COMPLETIONS,
        decay_half_life_s: float = DEFAULT_DECAY_HALF_LIFE_S,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        failure_threshold: int | None = None,
        policy: BackpressurePolicy | None = None,
    ):
        super().__init__(policy=policy)
        # bool is an int subclass, so it is rejected explicitly.
        for name, value in (
            ("high_water_s", high_water_s),
            ("low_water_s", low_water_s),
            ("alpha", alpha),
            ("decay_half_life_s", decay_half_life_s),
            ("cooldown_s", cooldown_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            try:
                float(value)
            except OverflowError as e:
                raise ValueError(f"{name} must fit in a float, got {value!r}") from e
        if type(warmup_completions) is not int:
            raise ValueError(
                f"warmup_completions must be an integer, got {warmup_completions!r}"
            )
        if warmup_completions < 0:
            raise ValueError(
                f"warmup_completions must be >= 0, got {warmup_completions}"
            )
        if failure_threshold is not None and type(failure_threshold) is not int:
            raise ValueError(
                f"failure_threshold must be an integer, got {failure_threshold!r}"
            )
        if not (0 < alpha <= 1):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        # The comparisons below also reject NaN.
        for name, value in (
            ("high_water_s", high_water_s),
            ("low_water_s", low_water_s),
        ):
            if not 0 < value < float("inf"):
                raise ValueError(f"{name} must be > 0 and finite, got {value}")
        if not decay_half_life_s > 0:
            raise ValueError(
                "decay_half_life_s must be > 0 (use inf to disable decay), "
                f"got {decay_half_life_s}"
            )
        if not 0 <= cooldown_s < float("inf"):
            raise ValueError(f"cooldown_s must be >= 0 and finite, got {cooldown_s}")
        if low_water_s > high_water_s:
            raise ValueError(
                f"low_water_s ({low_water_s}) must be <= high_water_s ({high_water_s})"
            )
        if failure_threshold is not None and failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1, got {failure_threshold}")

        self._alpha = alpha
        self._high = high_water_s
        self._low = low_water_s
        self._warmup_completions = warmup_completions
        self._decay_half_life_s = decay_half_life_s
        self._cooldown_s = cooldown_s
        # Exponential moving average of store latency in seconds.
        self._ema: float = 0.0
        # Whether the tier is currently considered under pressure.
        self._under_pressure: bool = False
        # Number of store completions observed (for warmup gating).
        self._completions: int = 0
        # Samples collected during warmup; used to seed the EMA.
        self._warmup_samples: list[float] = []
        # Monotonic timestamp of the last EMA update; used for idle decay.
        self._last_update: float = 0.0
        # Consecutive completions with EMA below low watermark.
        self._healthy_streak: int = 0
        # Monotonic timestamp when pressure was last cleared (for cooldown).
        self._pressure_cleared_at: float = 0.0
        self._cooldown_count: int = 0
        # Consecutive failed stores that trigger pressure; None ignores
        # failures.
        self._failure_threshold = failure_threshold
        self._consecutive_failures: int = 0
        # Transient failures since the last successful store, up to
        # DEFAULT_TRANSIENT_FAILURES_IGNORED.
        self._transient_failures: int = 0
        # Failure-induced pressure can start before warmup completes, so it
        # must be allowed to decay during warmup.
        self._failure_tripped: bool = False

    def _apply_idle_decay(self) -> None:
        """Decay the EMA toward zero based on elapsed idle time.

        Uses the formula `ema * 0.5^(dt / half_life)` so the EMA
        halves every `decay_half_life_s` seconds of silence.  This
        lets the detector recover from pressure when no stores are
        attempted (and therefore no completions arrive to update the
        EMA organically).
        """
        now = time.monotonic()
        dt = now - self._last_update
        if dt <= 0:
            return
        self._ema *= 0.5 ** (dt / self._decay_half_life_s)
        self._last_update = now

    def update(self, elapsed_s: float, num_bytes: int) -> None:
        # A successful store ends both failure counts, even one that wrote
        # nothing because every block was already present (num_bytes == 0),
        # which the base update() doesn't pass on.
        self._consecutive_failures = 0
        self._transient_failures = 0
        super().update(elapsed_s, num_bytes)

    def on_store_completed(self, elapsed_s: float, num_bytes: int) -> None:
        now = time.monotonic()
        s_per_mib = elapsed_s / (num_bytes / self._MIB)
        self._consecutive_failures = 0
        self._transient_failures = 0
        self._completions += 1
        if self._completions <= self._warmup_completions:
            self._warmup_samples.append(s_per_mib)
            if self._completions == self._warmup_completions:
                self._ema = sum(self._warmup_samples) / len(self._warmup_samples)
                self._last_update = now
            return
        self._ema = self._alpha * s_per_mib + (1 - self._alpha) * self._ema
        self._last_update = now
        if self._ema > self._high:
            self._under_pressure = True
            self._pressure_cleared_at = 0.0
            self._healthy_streak = 0
        elif self._ema < self._low:
            if self._under_pressure:
                self._pressure_cleared_at = now
                self._cooldown_count = 0
            self._under_pressure = False
            self._failure_tripped = False
            self._healthy_streak += 1
        else:
            self._healthy_streak = 0

    def on_store_failed(self, kind: IOFailureKind = IOFailureKind.UNKNOWN) -> None:
        """Enter pressure after `failure_threshold` consecutive failures.

        Up to `DEFAULT_TRANSIENT_FAILURES_IGNORED` transient failures since
        the last successful store are ignored: they leave
        `_consecutive_failures` and `_healthy_streak` alone. Failures of other
        kinds count as usual and don't restart that allowance; once it is used
        up, transient failures count too.

        Idle decay then lets probe stores through. A failed probe re-enters
        pressure at once, except a transient one while the allowance lasts,
        which is ignored like any other; a successful probe resets both
        counts.
        """
        if self._failure_threshold is None:
            return
        if (
            kind is IOFailureKind.TRANSIENT
            and self._transient_failures < self.DEFAULT_TRANSIENT_FAILURES_IGNORED
        ):
            self._transient_failures += 1
            return
        self._consecutive_failures += 1
        self._healthy_streak = 0
        if self._consecutive_failures < self._failure_threshold:
            return
        self._ema = max(
            self._ema, min(self._high * self._FAILURE_EMA_FACTOR, sys.float_info.max)
        )
        self._last_update = time.monotonic()
        self._under_pressure = True
        self._failure_tripped = True
        self._pressure_cleared_at = 0.0

    def is_under_pressure(self) -> bool:
        if self._under_pressure and (
            self._completions >= self._warmup_completions or self._failure_tripped
        ):
            self._apply_idle_decay()
            if self._ema < self._low:
                self._under_pressure = False
                self._failure_tripped = False
                self._pressure_cleared_at = time.monotonic()
                self._cooldown_count = 0
        return self._under_pressure

    def is_healthy(self) -> bool:
        """True when the tier has been consistently fast.

        After `_HEALTHY_THRESHOLD` consecutive store completions with
        EMA below the low watermark (and no active pressure), the
        detector enters a healthy fast-path: `should_store()` returns
        `True` immediately, skipping the policy check entirely.
        """
        return (
            not self._under_pressure and self._healthy_streak >= self._HEALTHY_THRESHOLD
        )

    def should_store(self, num_blocks: int) -> bool:
        under_pressure = self.is_under_pressure()
        if self.is_healthy():
            return True
        if (
            not under_pressure
            and self._pressure_cleared_at > 0
            and time.monotonic() - self._pressure_cleared_at < self._cooldown_s
        ):
            self._cooldown_count += 1
            if self._cooldown_count % 2 == 0:
                self._policy.on_store_skipped(num_blocks)
                return False
        return super().should_store(num_blocks)

    def reset(self) -> None:
        self._ema = 0.0
        self._under_pressure = False
        self._completions = 0
        self._warmup_samples.clear()
        self._last_update = 0.0
        self._healthy_streak = 0
        self._pressure_cleared_at = 0.0
        self._cooldown_count = 0
        self._consecutive_failures = 0
        self._transient_failures = 0
        self._failure_tripped = False
        self._policy.reset()

    @property
    def store_latency_ema(self) -> float:
        return self._ema

    @store_latency_ema.setter
    def store_latency_ema(self, value: float) -> None:
        self._ema = value

    @property
    def stats(self) -> dict[str, float]:
        return {
            "store_latency_ema": self._ema,
            "consecutive_store_failures": self._consecutive_failures,
        }
