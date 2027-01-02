# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, soft-SLO prefill admission with delayed device timing feedback.

No CUDA calls or model dependencies belong here. A budget is provisional until
the scheduler commits its actual allocation result; failed allocations cost no
service credit. Memory feasibility remains the KV manager's responsibility.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median

# Below this sample size, small errors in fixed step cost dominate the
# per-token estimate. Timing still drives step backoff for these batches.
_MIN_PREFILL_SAMPLE_UNITS = 64
_ABSOLUTE_DRAIN_GRANT_TOKENS = 1024
_SCALED_DRAIN_PROBE_TOKENS = 128
_SMALL_DRAIN_STEPS_BEFORE_PROBE = 6


@dataclass
class PrefillBudget:
    limit_ms: float
    token_ms: float
    max_tokens: int
    request_limit_ms: float | None = None
    aged_prefill_ids: frozenset[str] = frozenset()
    escape_priority_ids: frozenset[str] = frozenset()
    drain_only: bool = False
    drain_grant_tokens: int = 0
    calibration_cap: int | None = None
    used_ms: float = field(default=0.0, init=False)
    _costs: dict[str, float] = field(default_factory=dict, init=False)
    _escape_request: str | None = field(default=None, init=False)

    @property
    def force_progress(self) -> bool:
        return bool(self.aged_prefill_ids)

    def limit(self, request_id: str, tokens: int, context: int) -> int:
        # A conservative context-weighted bootstrap, refined by device feedback.
        unit_ms = self.token_ms * (1.0 + context / 8192)
        available = max(0.0, self.limit_ms - self.used_ms)
        if self.drain_grant_tokens and not self._costs:
            return min(tokens, self.max_tokens, self.drain_grant_tokens)
        if (
            request_id in self.aged_prefill_ids
            and request_id not in self._costs
            and self._escape_request in (None, request_id)
            and (not self.escape_priority_ids or request_id in self.escape_priority_ids)
            and min(tokens, self.max_tokens) > 0
            and available < unit_ms
        ):
            # Allow one escape per step even after ordinary prefill was
            # charged. Reserve it across repeated allocation attempts. A
            # waiting request that has been deferred by this same budget
            # (escape_priority_ids) takes the escape ahead of a running one:
            # it has had no share at all, where a running request has.
            self._escape_request = request_id
            return 1
        if self.request_limit_ms is not None:
            # A long running prompt must leave admission room for other prompts.
            # Permit one token when a fair share is smaller than a token's cost.
            available = min(available, max(unit_ms, self.request_limit_ms))
        grant = min(tokens, self.max_tokens, int(available / unit_ms))
        if self.calibration_cap is not None and request_id not in self._costs:
            # token_ms is still the caller's unverified bootstrap value, not
            # a real measurement (see AdaptivePrefillController.complete()).
            # Sizing a first chunk off it can admit far more device work than
            # this hardware actually finishes within the soft target, which
            # then costs many steps of scale/credit backoff to recover from.
            # Cap only the request's first grant under this budget so the
            # very first real sample stays small and informative.
            grant = min(grant, self.calibration_cap)
        return grant

    def admit(self, request_id: str, tokens: int, context: int) -> None:
        cost = tokens * self.token_ms * (1.0 + context / 8192)
        self.used_ms += cost - self._costs.get(request_id, 0.0)
        self._costs[request_id] = cost

    def refund(self, request_id: str) -> None:
        self.used_ms -= self._costs.pop(request_id, 0.0)
        if self._escape_request == request_id:
            self._escape_request = None
        if not self._costs:
            self.used_ms = 0.0


@dataclass(frozen=True)
class PendingStep:
    units: float
    decode_reqs: int
    reserved_ms: float
    drain_only: bool = False
    drain_grant_tokens: int = 0


class AdaptivePrefillController:
    """Feedback controller, not a hard latency or overload guarantee.

    Service credits give prefill a bounded allowance even when decode consumes
    the estimated target. This deliberately trades a soft decode target against
    progress; it never overrides the engine's allocation/alignment rules.
    """

    def __init__(
        self,
        target_ms: float = 40,
        token_ms: float = 0.02,
        min_share: float = 0.1,
        max_wait_ms: float = 250,
    ):
        if not all(
            math.isfinite(x) and x > 0
            for x in (target_ms, token_ms, min_share, max_wait_ms)
        ):
            raise ValueError("Adaptive prefill parameters must be finite and positive")
        if min_share >= 1:
            raise ValueError("min_share must be less than one")
        self.target_ms = target_ms
        self.token_ms = token_ms
        self.min_share = min_share
        self.max_wait_ms = max_wait_ms
        self.decode_ms = 1.0
        self.step_ms = 0.0
        self._has_step_baseline = False
        self._decode_timings: deque[tuple[int, float]] = deque(maxlen=32)
        self._prefill_costs: deque[float] = deque(maxlen=5)
        self._prefill_sample: tuple[float, float] | None = None
        self.scale = 1.0
        self._small_drain_steps = 0
        self.credit_ms = 0.0
        self.last_progress: dict[str, float] = {}
        self.pending: dict[int, PendingStep] = {}
        self._budget_deferred_waiting: dict[str, float] = {}

    def record_waiting_grant(self, request_id: str, tokens: int, now: float) -> None:
        if tokens == 0:
            self._budget_deferred_waiting.setdefault(request_id, now)
        else:
            self._budget_deferred_waiting.pop(request_id, None)

    def begin(
        self,
        now: float,
        decode_reqs: int,
        max_tokens: int,
        prefill_ids: set[str],
        *,
        running_prefill_ids: set[str] | None = None,
        allow_drain_recovery: bool = False,
        has_free_running_slot: bool = True,
    ) -> PrefillBudget:
        self.last_progress = {
            rid: self.last_progress.get(rid, now) for rid in prefill_ids
        }
        if not prefill_ids:
            self.credit_ms = 0
        else:
            self.credit_ms = min(
                self.target_ms, self.credit_ms + self.target_ms * self.min_share
            )
        inflight = sum(step.reserved_ms for step in self.pending.values())
        step_allowance = max(
            0.0,
            self.target_ms * self.scale - self.step_ms - self.decode_ms * decode_reqs,
        )
        # A prefill-only step can already occupy the device when decode arrives.
        # Carry that cost into the first mixed step, then use a per-step budget
        # for consecutive mixed steps while preserving the two-step queue bound.
        step_reserve = (
            sum(
                step.reserved_ms
                for step in self.pending.values()
                if not step.decode_reqs
            )
            if decode_reqs
            else inflight
        )
        allowance = max(0.0, step_allowance - step_reserve)
        age_candidates = (
            prefill_ids if running_prefill_ids is None else running_prefill_ids
        )
        self._budget_deferred_waiting = {
            rid: since
            for rid, since in self._budget_deferred_waiting.items()
            if rid in prefill_ids and rid not in age_candidates
        }
        aged_running = frozenset(
            rid
            for rid in prefill_ids & age_candidates
            if (now - self.last_progress[rid]) * 1000 >= self.max_wait_ms
        )
        aged_waiting = frozenset(
            rid
            for rid, since in self._budget_deferred_waiting.items()
            if (now - since) * 1000 >= self.max_wait_ms
        )
        aged = aged_running | aged_waiting
        if aged or decode_reqs == 0:
            # Already-issued work must finish before spending the same reserve.
            allowance = max(allowance, max(0, self.credit_ms - inflight))
        if (
            decode_reqs == 0
            and not any(step.decode_reqs for step in self.pending.values())
            and len(self.pending) < 2
        ):
            # With no decode in the pipeline, allow the next prefill step its
            # own time budget instead of repeatedly splitting one queued budget.
            allowance = max(allowance, step_allowance)
        drain_only = (
            allow_drain_recovery
            and bool(prefill_ids)
            and not decode_reqs
            and not any(step.decode_reqs for step in self.pending.values())
        )
        absolute_overhead = drain_only and self.step_ms >= self.target_ms
        scaled_overhead = (
            drain_only
            and self.step_ms >= self.target_ms * self.scale
            and self._small_drain_steps >= _SMALL_DRAIN_STEPS_BEFORE_PROBE
        )
        drain_grant_tokens = 0
        if absolute_overhead:
            # Fixed overhead already exceeds the soft target. Batch useful
            # progress into one bounded grant until that step completes.
            allowance = 0.0
            aged = frozenset()
            if not self.pending:
                drain_grant_tokens = _ABSOLUTE_DRAIN_GRANT_TOKENS
        elif scaled_overhead and len(self.pending) < 2:
            prior = next(iter(self.pending.values()), None)
            if prior is None or (
                0 < prior.units < _MIN_PREFILL_SAMPLE_UNITS
                and not prior.drain_grant_tokens
            ):
                # Probe behind at most one ordinary tiny step. Never queue a
                # second probe before its predecessor returns.
                allowance = 0.0
                aged = frozenset()
                drain_grant_tokens = _SCALED_DRAIN_PROBE_TOKENS
        if len(self.pending) >= 2:
            allowance = 0.0
        return PrefillBudget(
            allowance,
            self.token_ms,
            max_tokens,
            allowance / max(1, len(prefill_ids)),
            aged_prefill_ids=aged if len(self.pending) < 2 else frozenset(),
            escape_priority_ids=(
                aged_waiting
                if len(self.pending) < 2 and has_free_running_slot
                else frozenset()
            ),
            drain_only=drain_only,
            drain_grant_tokens=drain_grant_tokens,
            calibration_cap=(
                (
                    # A second differently-sized probe while the first is
                    # still unused: pick a size that can't match it, so the
                    # two-point slope below gets real variation to measure
                    # rather than two identical, uninformative samples.
                    _SCALED_DRAIN_PROBE_TOKENS // 2
                    if not self._has_step_baseline and self._prefill_sample is not None
                    else _SCALED_DRAIN_PROBE_TOKENS
                )
                if len(self._prefill_costs) < 3
                else None
            ),
        )

    def commit(
        self,
        step_id: int,
        budget: PrefillBudget,
        actual: dict[str, int],
        contexts: dict[str, int],
        decode_reqs: int,
        now: float,
    ) -> None:
        units = 0.0
        for rid, count in actual.items():
            if rid in contexts:
                units += count * (1.0 + contexts[rid] / 8192)
                self.last_progress[rid] = now
        cost = units * budget.token_ms
        self.credit_ms = max(0.0, self.credit_ms - cost)
        self.pending[step_id] = PendingStep(
            units,
            decode_reqs,
            cost,
            budget.drain_only,
            budget.drain_grant_tokens if units else 0,
        )

    def complete(self, step_id: int, device_ms: float | None) -> None:
        step = self.pending.pop(step_id, None)
        if step is None:
            return
        if device_ms is None or not math.isfinite(device_ms) or device_ms <= 0:
            self._small_drain_steps = 0
            return
        if (
            step.drain_only
            and not step.decode_reqs
            and 0 < step.units < _MIN_PREFILL_SAMPLE_UNITS
            and not step.drain_grant_tokens
        ):
            self._small_drain_steps += 1
        else:
            self._small_drain_steps = 0
        if device_ms > self.target_ms:
            self.scale = max(0.1, self.scale * 0.7)
        elif device_ms < self.target_ms * 0.8:
            self.scale = min(1.0, self.scale + 0.1)
        if step.units:
            # Net out decode's share so a mixed (prefill+decode) step and an
            # isolated prefill-only step (decode_reqs == 0, net_ms ==
            # device_ms) can share one two-point fit below. One sample alone
            # can't separate fixed step overhead from per-token cost - e.g.
            # solving for step_ms using this call's own, still-unverified
            # token_ms would just reproduce that same guess as "measured"
            # from a later sample at the same units, never actually
            # learning anything. A second, differently-sized sample (see
            # calibration_cap above) resolves both by slope instead.
            net_ms = device_ms - self.decode_ms * step.decode_reqs
            if self._has_step_baseline:
                if not step.decode_reqs:
                    self.step_ms = min(self.step_ms, device_ms)
            elif self._prefill_sample is not None:
                units, elapsed = self._prefill_sample
                delta = step.units - units
                if abs(delta) >= 1:
                    slope = (net_ms - elapsed) / delta
                    overhead = net_ms - slope * step.units
                    if slope > 0 and overhead >= 0:
                        self.step_ms = overhead
                        self._has_step_baseline = True
            if not self._has_step_baseline:
                self._prefill_sample = (step.units, net_ms)
            elif not step.decode_reqs:
                self._prefill_sample = (step.units, device_ms)
            # One timing cannot distinguish fixed overhead from per-token cost.
            # Keep the bootstrap until a decode baseline or varying prefill sizes
            # identify overhead, and use a short median to reject isolated spikes.
            if self._has_step_baseline:
                residual = device_ms - self.step_ms - self.decode_ms * step.decode_reqs
                if residual > 0 and step.units >= _MIN_PREFILL_SAMPLE_UNITS:
                    self._prefill_costs.append(residual / step.units)
                    if len(self._prefill_costs) >= 3:
                        measured = median(self._prefill_costs)
                        weight = 0.5 if measured > self.token_ms else 0.05
                        self.token_ms = max(
                            1e-6, (1 - weight) * self.token_ms + weight * measured
                        )
        elif step.decode_reqs:
            self._decode_timings.append((step.decode_reqs, device_ms))
            timings: dict[int, float] = {}
            for count, elapsed in self._decode_timings:
                timings[count] = min(timings.get(count, elapsed), elapsed)
            if len(timings) > 1:
                # A one-off stall (e.g. JIT/kernel compilation during
                # inference) on a count seen only rarely can set that
                # bucket's min far above every other bucket's. Left in,
                # it biases the regression toward a much higher step_ms
                # for as long as that count stays the deque's only
                # sample, starving prefill of budget in the meantime.
                # Drop buckets far above the best-observed bucket; a
                # genuine, repeated cost at that count will set its own
                # floor again from later samples.
                floor = min(timings.values())
                timings = {
                    count: elapsed
                    for count, elapsed in timings.items()
                    if elapsed <= 2.5 * floor
                }
            mean_count = sum(timings) / len(timings)
            mean_ms = sum(timings.values()) / len(timings)
            variance = sum((count - mean_count) ** 2 for count in timings)
            self.decode_ms = (
                max(
                    0.0,
                    sum(
                        (count - mean_count) * (elapsed - mean_ms)
                        for count, elapsed in timings.items()
                    )
                    / variance,
                )
                if variance
                else 0.0
            )
            # A single decode population identifies only the whole batch cost.
            self.step_ms = max(0.0, mean_ms - self.decode_ms * mean_count)
            self._has_step_baseline = True
