# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler that sets its admission limit and prefill timing from TPOT and TTFT
targets met at a percentile. Design: docs/design/slo_scheduler.md."""

import bisect
import itertools
import math
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.step_cost_model import StepCostModel, median
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# The periodic log line reports TPOT and TTFT over this many recent requests;
LOG_RECENT_REQUESTS = 200

# Feedback loops constants.
_QUEUED = (RequestStatus.WAITING, RequestStatus.PREEMPTED)
REACTION_S = 60.0
MIN_GAIN = 0.005
MAX_GAIN = 0.05
MIN_WINDOW_MISSES = 20
MAX_LOG_SCALE = math.log(4.0)

# Prefill sizing: a chunk goes only once the step's fixed cost is at most
# PREFILL_FIXED_SHARE of it; it may overdraw the credit by BORROW_STEPS step
# budgets and add at most MAX_STALL_STEPS step budgets to its step.
PREFILL_FIXED_SHARE = 1 / 3
BORROW_STEPS = 2.0
MAX_STALL_STEPS = 16.0


@dataclass
class SLOConfig:
    tpot_ms: float
    """TPOT target in ms: (last token time - first token time) / (outputs - 1)."""
    percentile: float = 90.0
    """Percent of requests that must meet each target."""
    ttft_s: float | None = None
    """TTFT target in s, from request arrival to its first token. None turns the
    TTFT loop off."""
    max_relax: float = 1.0
    """While prefill is forced, steps may take up to this times the step budget,
    and a request's TPOT target loosens in proportion to its forced steps.
    1 keeps the TPOT target strict."""
    slo_window_s: float = 1200.0
    """Seconds of finished requests the TPOT loop counts misses over, extended to
    at least ceil(MIN_WINDOW_MISSES / (1 - percentile / 100)) requests."""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SLOConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown SLO scheduler settings: {sorted(unknown)}")
        return cls(**raw)


def quantile(values: Sequence[float], q: float) -> float:
    """Quantile q in [0, 1] of `values`, interpolated linearly between ranks."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def decode_fit(decode_ms: Callable[[int], float], step_ms: float, max_reqs: int) -> int:
    """Largest n in [1, max_reqs] with decode_ms(n) <= step_ms. Every n is
    checked: measured step times are not monotone in the batch size."""
    return max(
        (n for n in range(2, max_reqs + 1) if decode_ms(n) <= step_ms), default=1
    )


def largest_within(cost: Callable[[int], float], full: int, ms: float) -> int:
    """Largest prefix of `full` tokens whose cost fits `ms`, 0 if none. The cost
    rises with tokens."""
    if cost(full) <= ms:
        return full
    lo, hi = 0, full
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if cost(mid) <= ms else (lo, mid)
    return lo


def efficient_chunk(cost: Callable[[int], float], full: int) -> int:
    """Fewest of `full` tokens whose cost is at least the step's fixed cost (that
    of one token) over PREFILL_FIXED_SHARE; `full` if even it costs less."""
    target = cost(1) / PREFILL_FIXED_SHARE
    if cost(full) <= target:
        return full
    lo, hi = 1, full
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if cost(mid) >= target else (mid, hi)
    return hi


def tail_step(over: bool, tail: float, gain: float) -> float:
    """Robbins-Monro step toward a `tail` miss rate: -gain x (1 - tail) on a
    miss, +gain x tail on a hit, so the mean step is zero at that rate."""
    return gain * (tail - float(over))


def tpot_step(
    miss: bool,
    limited_share: float,
    limited_rate: float,
    tail: float,
    gain: float,
    miss_weight: float = 1.0,
) -> float:
    """Change in log k for one finished request: -gain x (1 - tail) x miss_weight
    on a miss, +gain x tail x limited_share / max(limited_rate, tail) on a hit,
    so only hits on steps the budget limited raise k."""
    if miss:
        return -gain * (1.0 - tail) * miss_weight
    return gain * tail * limited_share / max(limited_rate, tail)


def reaction_gain(events_per_s: float) -> float:
    """Per-event gain 1 / (events_per_s x REACTION_S), clipped to [MIN_GAIN,
    MAX_GAIN], so a loop moves about 1 in log scale per REACTION_S."""
    if events_per_s <= 0.0:
        return MAX_GAIN
    return min(max(1.0 / (events_per_s * REACTION_S), MIN_GAIN), MAX_GAIN)


class EventRate:
    """Events per second over the last `window_s`, divided by at least
    REACTION_S so the first events after startup do not read as a burst."""

    def __init__(self, window_s: float, start: float) -> None:
        self._window_s = window_s
        self._start = start
        self._times: deque[float] = deque()

    def add(self, t: float) -> None:
        self._times.append(t)
        while self._times[0] < t - self._window_s:
            self._times.popleft()

    def rate(self, now: float) -> float:
        span = max(min(now - self._start, self._window_s), REACTION_S)
        return len(self._times) / span


class DecodeCorrection:
    """Measured / profiled decode-only step time, clipped to [0.5, 2], per batch
    size: median of the last `window` ratios once there are `min_samples`,
    else a running average over all sizes with gain `gain`."""

    def __init__(
        self, window: int = 50, min_samples: int = 10, gain: float = 0.02
    ) -> None:
        self._window = window
        self._min_samples = min_samples
        self._gain = gain
        self._ratios: dict[int, deque[float]] = {}
        self._medians: dict[int, float] = {}
        self.overall = 1.0

    def add(self, num_decodes: int, ratio: float) -> None:
        ratio = min(max(ratio, 0.5), 2.0)
        self.overall += self._gain * (ratio - self.overall)
        ratios = self._ratios.setdefault(num_decodes, deque(maxlen=self._window))
        ratios.append(ratio)
        if len(ratios) >= self._min_samples:
            self._medians[num_decodes] = median(ratios)

    def scale(self, num_decodes: int) -> float:
        return self._medians.get(num_decodes, self.overall)


class PrefillCorrection:
    """Measured / profiled prefill time, clipped to [0.3, 3], per (with decodes,
    CUDA graph, chunk bucket): median of the last `window` ratios once there are
    `min_samples`, else the median of the last 4 x `window` of the same kind."""

    # Buckets below the smallest profiled chunk, for a cached prompt's tail.
    SMALL_CHUNKS = (16, 64, 256)

    def __init__(
        self, chunk_sizes: Sequence[int], window: int = 25, min_samples: int = 3
    ) -> None:
        self._edges = sorted(
            {*chunk_sizes, *(c for c in self.SMALL_CHUNKS if c < min(chunk_sizes))}
        )
        self._min_samples = min_samples
        self._ratios: dict[tuple[bool, bool, int], deque[float]] = {}
        self._medians: dict[tuple[bool, bool, int], float] = {}
        self._window = window
        self._recent: dict[bool, deque[float]] = {
            kind: deque(maxlen=4 * window) for kind in (False, True)
        }
        self._fallback = {False: 1.0, True: 1.0}

    def _key(
        self, num_decodes: int, chunk: int, graphed: bool
    ) -> tuple[bool, bool, int]:
        bucket = min(bisect.bisect_left(self._edges, chunk), len(self._edges) - 1)
        return (num_decodes > 0, graphed, bucket)

    def add(
        self, num_decodes: int, chunk: int, ratio: float, graphed: bool = False
    ) -> None:
        ratio = min(max(ratio, 0.3), 3.0)
        key = self._key(num_decodes, chunk, graphed)
        ratios = self._ratios.setdefault(key, deque(maxlen=self._window))
        ratios.append(ratio)
        recent = self._recent[key[0]]
        recent.append(ratio)
        if len(ratios) >= self._min_samples:
            self._medians[key] = median(ratios)
        self._fallback[key[0]] = median(recent)

    def scale(self, num_decodes: int, chunk: int, graphed: bool = False) -> float:
        key = self._key(num_decodes, chunk, graphed)
        return self._medians.get(key, self._fallback[key[0]])


@dataclass
class _Account:
    uncached_tokens: int
    first_token_time: float | None = None
    last_token_time: float = 0.0
    num_output_tokens: int = 0
    # Whether the request's TTFT has been counted against the target: once,
    # when it first waits past the target or else at its first token.
    ttft_counted: bool = False
    # Steps planned while the request decoded, those on which the step
    # budget limited something, and those that carried forced prefill.
    num_steps: int = 0
    num_limited_steps: int = 0
    num_forced_steps: int = 0


@dataclass
class _StepPlan:
    scheduled_time: float
    num_decodes: int
    prefill_tokens: int
    num_prefills: int
    reserved_ms: float
    context: float | None
    graphed: bool
    raw_extra_ms: float
    budget_ms: float


class SLOScheduler(AsyncScheduler):
    """Runs at most N requests, N the largest batch whose decode step fits
    S = k x tpot_ms x tokens per step; prefills the requests and tokens unspent S
    covers, borrowing once a projected TTFT passes theta. k, theta follow misses."""

    # The engine passes the step costs the workers timed at startup.
    needs_step_costs = True

    def __init__(
        self, *args, step_costs: dict[str, Any] | None = None, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        slo_config = self.scheduler_config.slo_config
        if not slo_config:
            raise ValueError("SLOScheduler needs --slo-config")
        self.slo = SLOConfig.from_dict(slo_config)
        if not step_costs:
            raise ValueError(
                "SLOScheduler has no step costs: the GPU model runner times them "
                "after CUDA graph capture, which did not run (enforce_eager or "
                "another model runner)"
            )
        self.cost_model = StepCostModel(step_costs["steps"], step_costs["meta"])
        source = "timed at startup ({} steps in {:.0f} s)".format(
            len(step_costs["steps"]), step_costs["meta"].get("elapsed_s", 0.0)
        )

        self.decode_tokens_per_req = 1 + self.num_spec_tokens
        if self.cost_model.decode_query_len != self.decode_tokens_per_req:
            logger.warning(
                "Step-cost profile decodes %d tokens per request, the server %d",
                self.cost_model.decode_query_len,
                self.decode_tokens_per_req,
            )
        self.token_ceiling = self.max_num_scheduled_tokens
        self.reqs_ceiling = self.max_num_active_reqs
        self.tpot_ms = self.slo.tpot_ms
        self.tail = 1.0 - self.slo.percentile / 100.0

        self.decode_correction = DecodeCorrection()
        self.prefill_correction = PrefillCorrection(self.cost_model.chunk_sizes)
        self.accepted_per_step = 1.0 + 0.5 * self.num_spec_tokens
        self.credit_ms = 0.0
        self.start_time = time.monotonic()
        self.decode_context: float | None = None
        self.kv_limit = self.reqs_ceiling

        # The TPOT loop: the log scale of the step budget, and the finished
        # requests of the SLO window with their limited shares.
        self.log_scale = 0.0
        self.window: deque[tuple[float, float, bool]] = deque()
        self.min_window = math.ceil(round(MIN_WINDOW_MISSES / self.tail, 6))
        self.limited_sum = 0.0
        self.window_misses = 0
        self.finish_rate = EventRate(self.slo.slo_window_s, self.start_time)
        self.tpot_gain = MAX_GAIN
        # The TTFT loop: the projected TTFT that forces prefill.
        self.theta_s = self.slo.ttft_s or 0.0
        self.first_token_rate = EventRate(self.slo.slo_window_s, self.start_time)
        self.ttft_gain = MAX_GAIN
        self.ttfts: deque[float] = deque(maxlen=LOG_RECENT_REQUESTS)
        self.ttft_misses: deque[bool] = deque(maxlen=LOG_RECENT_REQUESTS)

        self.accounts: dict[str, _Account] = {}
        self.finished_tpots: deque[float] = deque(maxlen=LOG_RECENT_REQUESTS)
        self.step_budget_ms = self._budget_ms(False)
        self.admit_limit = self._fit_limit(self.step_budget_ms)
        self.max_num_active_reqs = self.admit_limit
        self.plans: dict[int, _StepPlan] = {}
        self.last_output_time = 0.0

        self.log_time = self.start_time
        self.log_steps = 0
        self.log_prefill_steps = 0
        self.log_prefill_tokens = 0
        self.log_prefill_reqs = 0
        self.log_decodes = 0
        logger.info(
            "SLO scheduler: TPOT p%g <= %.2f ms, TTFT %s, admission limit %d "
            "of %d, %d-token prefill steps, step costs %s",
            self.slo.percentile,
            self.tpot_ms,
            "unbounded"
            if self.slo.ttft_s is None
            else f"<= {self.slo.ttft_s:g} s (steps up to "
            f"{self.slo.max_relax:g}x the budget to meet it)",
            self.admit_limit,
            self.reqs_ceiling,
            self.token_ceiling,
            source,
        )

    def add_request(self, request: Request) -> None:
        if request.request_id not in self.requests:
            cached = self.kv_cache_manager.get_num_cached_tokens(request)
            replay = min(self.prefix_replay_tokens, cached)
            uncached = max(request.num_tokens - cached + replay, 1)
            self.accounts[request.request_id] = _Account(uncached_tokens=uncached)
        super().add_request(request)

    def _uncached(self, request: Request) -> int:
        account = self.accounts.get(request.request_id)
        if account is not None and not request.num_computed_tokens:
            return account.uncached_tokens
        return request.num_tokens - request.num_computed_tokens

    def _queued(self) -> Iterator[Request]:
        return (r for r in self.waiting if r.status in _QUEUED)

    def _chunk_ms(self, num_decodes: int, chunk: int, num_prefills: int = 1) -> float:
        """Profiled ms that `chunk` prefill tokens add to a step with
        `num_decodes` decodes, times the prefill correction for that step."""
        graphed = self.cost_model.graphed(num_decodes, chunk)
        return self.prefill_correction.scale(
            num_decodes, chunk, graphed
        ) * self.cost_model.prefill_ms(chunk, num_decodes, num_prefills)

    def _decode_ms(self, num_decodes: int, context: float | None) -> float:
        return self.decode_correction.scale(num_decodes) * self.cost_model.decode_ms(
            num_decodes, context
        )

    def _budget_ms(self, forced: bool) -> float:
        """S = k x tpot_ms x accepted tokens per step, times max_relax while
        prefill is forced."""
        relax = self.slo.max_relax if forced else 1.0
        return math.exp(self.log_scale) * self.tpot_ms * self.accepted_per_step * relax

    def _fit_limit(self, budget_ms: float) -> int:
        """Largest batch whose corrected decode step fits `budget_ms`, at most
        the KV cache estimate; records whether the TPOT target, the KV cache or
        max_num_seqs binds."""
        fit = decode_fit(
            lambda n: self._decode_ms(n, self.decode_context),
            budget_ms,
            self.reqs_ceiling,
        )
        if self.kv_limit < fit:
            self.limit_reason = "KV cache"
        elif fit >= self.reqs_ceiling:
            self.limit_reason = "max_num_seqs"
        else:
            self.limit_reason = "TPOT target"
        return max(min(fit, self.kv_limit), 1)

    def _credit_cap(self, num_decodes: int) -> float:
        """Bound on the credit either way: twice the corrected ms of a
        `token_ceiling` chunk, at least one step budget, so a full chunk can be
        saved for and one forced chunk borrowed."""
        return max(
            2.0 * self._chunk_ms(num_decodes, self.token_ceiling), self.step_budget_ms
        )

    def _pending_prefill(self, free_slots: int) -> list[int]:
        """Prompt tokens of each request the next step could prefill, in the
        order it fills them: running requests mid-prefill, then the first
        `free_slots` queued ones."""
        pending = [
            r.num_tokens - r.num_computed_tokens
            for r in self.running
            if r.is_prefill_chunk
        ]
        pending += [
            self._uncached(r)
            for r in itertools.islice(self._queued(), max(free_slots, 0))
        ]
        return pending

    def _remaining_prefill_s(self, request: Request) -> float:
        """Seconds to prefill the request's uncached tokens alone on an idle
        engine, at the corrected rate of a `token_ceiling` chunk."""
        solo_ms = self._chunk_ms(0, self.token_ceiling) / self.token_ceiling
        return self._uncached(request) * solo_ms / 1000.0

    def _projected_ttft_s(self, request: Request, wall: float) -> float:
        """Lowest TTFT the request can still get: seconds since arrival plus
        `_remaining_prefill_s`."""
        return wall - request.arrival_time + self._remaining_prefill_s(request)

    def _awaiting_first_token(self) -> Iterator[Request]:
        """Queued requests and running ones still in their first prefill."""
        return itertools.chain(
            self._queued(),
            (r for r in self.running if r.is_prefill_chunk and not r.num_output_tokens),
        )

    def _scan_overdue(self) -> bool:
        """True if a request awaiting its first token has projected TTFT in
        [theta, ttft_s), which forces prefill. One with projected TTFT >= ttft_s
        cannot meet it whatever prefill does now: it counts as a TTFT miss at
        once, a single time, and does not force prefill."""
        ttft_s = self.slo.ttft_s
        if ttft_s is None:
            return False
        wall = time.time()
        forced = False
        for request in self._awaiting_first_token():
            projected = self._projected_ttft_s(request, wall)
            if projected < self.theta_s:
                continue
            if projected < ttft_s:
                forced = True
                continue
            account = self.accounts.get(request.request_id)
            if account is not None and not account.ttft_counted:
                account.ttft_counted = True
                self._count_ttft(True)
        return forced

    def _choose_prefill(
        self, num_decodes: int, pending: Sequence[int], forced: bool
    ) -> tuple[int, int, float]:
        """(requests, tokens, reserved ms): the most the credit covers, plus a
        borrow of BORROW_STEPS step budgets (the credit cap when forced), within
        MAX_STALL_STEPS step budgets; sent once that reaches `efficient_chunk` or
        all pending, forced or not. A chunk ending under a quarter of that short
        of a request's end finishes the request. With no decodes, all at once
        and unreserved. Else (0, 0, 0)."""
        max_tokens = self.token_ceiling - num_decodes * self.decode_tokens_per_req
        ends = list(itertools.accumulate(pending))
        if not ends or ends[-1] <= 0 or max_tokens <= 0:
            return 0, 0, 0.0
        full = min(ends[-1], max_tokens)

        def requests(tokens: int) -> int:
            return bisect.bisect_left(ends, tokens) + 1

        def cost(tokens: int) -> float:
            return self._chunk_ms(num_decodes, tokens, requests(tokens))

        if num_decodes == 0:
            return requests(full), full, 0.0
        budget = self.step_budget_ms
        borrow = self._credit_cap(num_decodes) if forced else BORROW_STEPS * budget
        floor = efficient_chunk(cost, full)
        stall = max(MAX_STALL_STEPS * budget, cost(floor))
        spend = min(self.credit_ms + borrow, stall)
        tokens = largest_within(cost, full, spend)
        if tokens < floor:
            return 0, 0, 0.0
        end = min(ends[requests(tokens) - 1], full)
        if end - tokens < floor / 4 and cost(end) <= stall:
            tokens = end
        return requests(tokens), tokens, cost(tokens)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        now = time.monotonic()
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        num_decodes = len(decoding)
        context = (
            sum(r.num_computed_tokens for r in decoding) / num_decodes
            if num_decodes
            else None
        )
        if num_decodes:
            self.decode_context = context
        usage = self.kv_cache_manager.usage
        if self.running and usage > 0.0:
            self.kv_limit = max(int(len(self.running) / usage), 1)

        forced = self._scan_overdue()
        self.step_budget_ms = self._budget_ms(forced)
        self.admit_limit = self._fit_limit(self.step_budget_ms)
        self.max_num_active_reqs = self.admit_limit
        free_slots = self.admit_limit - len(self.running)
        held_back = free_slots <= 0 and next(self._queued(), None) is not None

        pending = self._pending_prefill(free_slots)
        num_prefills, chunk, reserved_ms = self._choose_prefill(
            num_decodes, pending, forced
        )
        deferred = num_decodes > 0 and sum(pending) > 0 and chunk == 0
        limited = held_back or deferred
        for request in decoding:
            account = self.accounts.get(request.request_id)
            if account is not None and account.first_token_time is not None:
                account.num_steps += 1
                account.num_limited_steps += limited
                account.num_forced_steps += forced

        if chunk > 0:
            self.running.sort(key=lambda r: r.is_prefill_chunk)
            self.max_num_scheduled_tokens = min(
                self.token_ceiling,
                num_decodes * self.decode_tokens_per_req + chunk,
            )
            # Admit only the chosen requests the running ones do not cover.
            mid_prefill = len(self.running) - num_decodes
            self.max_num_active_reqs = len(self.running) + max(
                num_prefills - mid_prefill, 0
            )
            output = super().schedule(False)
        else:
            self.prefill_capacity_bound = False
            output = super().schedule(True)
        self.max_num_scheduled_tokens = self.token_ceiling
        self.max_num_active_reqs = self.admit_limit
        if output.preempted_req_ids:
            # The KV cache holds fewer requests than the limit admitted.
            self.kv_limit = max(min(self.kv_limit, len(self.running)), 1)

        if output.total_num_scheduled_tokens:
            decodes = 0
            prefill_tokens = 0
            prefills = 0
            for req_id, n in output.num_scheduled_tokens.items():
                request = self.requests[req_id]
                if n <= self.decode_tokens_per_req and request.num_output_tokens:
                    decodes += 1
                else:
                    prefill_tokens += n
                    prefills += 1
            if not (prefill_tokens and decodes):
                # Only a step with decodes settles the credit.
                reserved_ms = 0.0
            self.credit_ms -= reserved_ms
            self.plans[id(output)] = _StepPlan(
                now,
                decodes,
                prefill_tokens,
                prefills if prefill_tokens else 0,
                reserved_ms,
                context,
                self.cost_model.graphed(decodes, prefill_tokens),
                self.cost_model.prefill_ms(prefill_tokens, decodes, max(prefills, 1)),
                self.step_budget_ms,
            )
        return output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ):
        scheduled = [
            r
            for r in map(self.requests.get, scheduler_output.num_scheduled_tokens)
            if r is not None
        ]
        before = [r.num_output_tokens for r in scheduled]
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        now = time.monotonic()
        plan = self.plans.pop(id(scheduler_output), None)
        if plan is not None:
            self._observe_step(now, plan)
        self._observe_requests(now, scheduled, before)
        if now - self.log_time >= envs.VLLM_LOG_STATS_INTERVAL:
            self._log(now)
        return outputs

    def _observe_step(self, now: float, plan: _StepPlan) -> None:
        measured_ms = (now - max(self.last_output_time, plan.scheduled_time)) * 1000
        self.last_output_time = now
        decode_ms = self.cost_model.decode_ms(plan.num_decodes, plan.context)
        decode_scale = self.decode_correction.scale(plan.num_decodes)
        if plan.prefill_tokens == 0 and decode_ms > 0:
            self.decode_correction.add(plan.num_decodes, measured_ms / decode_ms)
        elif plan.raw_extra_ms > 0:
            extra_ms = max(measured_ms - decode_scale * decode_ms, 0.0)
            self.prefill_correction.add(
                plan.num_decodes,
                plan.prefill_tokens,
                extra_ms / plan.raw_extra_ms,
                plan.graphed,
            )
        if plan.num_decodes:
            self.credit_ms += plan.budget_ms - measured_ms + plan.reserved_ms
            cap = self._credit_cap(plan.num_decodes)
            self.credit_ms = min(max(self.credit_ms, -cap), cap)
        self.log_steps += 1
        self.log_prefill_steps += plan.prefill_tokens > 0
        self.log_prefill_tokens += plan.prefill_tokens
        self.log_prefill_reqs += plan.num_prefills
        self.log_decodes += plan.num_decodes

    def _observe_requests(
        self, now: float, scheduled: list[Request], before: list[int]
    ) -> None:
        gained = 0
        decoding = 0
        for request, prev in zip(scheduled, before):
            account = self.accounts.get(request.request_id)
            if account is None:
                continue
            g = request.num_output_tokens
            if g > prev:
                if account.first_token_time is None:
                    account.first_token_time = now
                    ttft = time.time() - request.arrival_time
                    self.ttfts.append(ttft)
                    if self.slo.ttft_s is not None and not account.ttft_counted:
                        account.ttft_counted = True
                        self._count_ttft(ttft >= self.slo.ttft_s)
                elif prev > 0:
                    gained += g - prev
                    decoding += 1
                account.last_token_time = now
                account.num_output_tokens = g
            if request.is_finished():
                self._finish(self.accounts.pop(request.request_id))
        if decoding:
            self.accepted_per_step += 0.01 * (
                gained / decoding - self.accepted_per_step
            )

    def _finish(self, account: _Account) -> None:
        g = account.num_output_tokens
        if g < 2 or account.first_token_time is None:
            return
        decode_s = account.last_token_time - account.first_token_time
        tpot = decode_s * 1000 / (g - 1)
        self.finished_tpots.append(tpot)
        steps = account.num_steps
        if steps == 0:
            return
        relax = 1.0 + (self.slo.max_relax - 1.0) * account.num_forced_steps / steps
        self._count_tpot(
            account.last_token_time,
            tpot > self.tpot_ms * relax,
            account.num_limited_steps / steps,
        )

    def _count_tpot(self, end_time: float, miss: bool, limited_share: float) -> None:
        """Add a finished request to the SLO window, drop entries older than
        slo_window_s while it keeps min_window, and step log k by `tpot_step`."""
        self.window.append((end_time, limited_share, miss))
        self.limited_sum += limited_share
        self.window_misses += miss
        while (
            self.window[0][0] < end_time - self.slo.slo_window_s
            and len(self.window) > self.min_window
        ):
            _, old_share, old_miss = self.window.popleft()
            self.limited_sum -= old_share
            self.window_misses -= old_miss
        # Hits carry the window's share of the budget only while the window
        # is within it: savings already made can be spent, not ones expected.
        under_budget = self.window_misses < self.tail * len(self.window)
        rate = self.limited_sum / len(self.window) if under_budget else 1.0
        self.finish_rate.add(end_time)
        self.tpot_gain = reaction_gain(self.finish_rate.rate(end_time))
        self.log_scale += tpot_step(
            miss,
            limited_share,
            rate,
            self.tail,
            self.tpot_gain,
            self.miss_weight(limited_share),
        )
        self.log_scale = min(max(self.log_scale, -MAX_LOG_SCALE), MAX_LOG_SCALE)

    def miss_weight(self, limited_share: float) -> float:
        """Weight of a TPOT miss: 1 while k > 1, where the budget itself lets steps
        pass the target; else the request's limited share, so misses a smaller
        budget would not have prevented do not lower k."""
        return 1.0 if self.log_scale > 0.0 else limited_share

    def _count_ttft(self, over: bool) -> None:
        """Step theta by ttft_s x `tail_step` for one TTFT, kept in [0, ttft_s]."""
        self.ttft_misses.append(over)
        now = time.monotonic()
        self.first_token_rate.add(now)
        self.ttft_gain = reaction_gain(self.first_token_rate.rate(now))
        ttft_s = self.slo.ttft_s
        assert ttft_s is not None
        step = ttft_s * tail_step(over, self.tail, self.ttft_gain)
        self.theta_s = min(max(self.theta_s + step, 0.0), ttft_s)

    def _log(self, now: float) -> None:
        for req_id in [r for r in self.accounts if r not in self.requests]:
            del self.accounts[req_id]
        pct = f"p{self.slo.percentile:g}"

        def recent(name: str, values: deque[float], unit: str, target: float | None):
            value = "-"
            if values:
                value = f"{quantile(list(values), 1.0 - self.tail):.2f} {unit}"
            goal = "no target" if target is None else f"target {target:.2f} {unit}"
            return f"{name} {pct}: {value} ({goal}, last {len(values)} reqs)"

        steps = max(self.log_steps, 1)
        prefill_steps = max(self.log_prefill_steps, 1)
        # Like the engine's stats line, stay quiet while nothing runs.
        log_fn = logger.info if self.log_steps else logger.debug
        log_fn(
            "SLO scheduler: %s, %s, Avg decode batch: %.1f reqs, Admission limit: "
            "%d reqs (set by %s), Avg prefill batch: %.0f tokens in %.1f reqs, "
            "Prefill steps: %.1f%%",
            recent("TPOT", self.finished_tpots, "ms", self.tpot_ms),
            recent("TTFT", self.ttfts, "s", self.slo.ttft_s),
            self.log_decodes / steps,
            self.admit_limit,
            self.limit_reason,
            self.log_prefill_tokens / prefill_steps,
            self.log_prefill_reqs / prefill_steps,
            100.0 * self.log_prefill_steps / steps,
        )
        window_full = len(self.window) >= self.min_window
        tpot_misses = self.window_misses / max(len(self.window), 1)
        if window_full and self.log_scale <= -MAX_LOG_SCALE and tpot_misses > self.tail:
            logger.warning(
                "SLO scheduler: TPOT target not met with the step budget at its "
                "minimum; the target is too tight for this model and hardware"
            )
        ttft_misses = sum(self.ttft_misses) / max(len(self.ttft_misses), 1)
        if self.theta_s == 0.0 and ttft_misses > self.tail:
            logger.warning(
                "SLO scheduler: TTFT target not met at this TPOT target and load, "
                "even with prefill forced for every waiting request"
            )
        self.log_time = now
        self.log_steps = self.log_prefill_steps = self.log_decodes = 0
        self.log_prefill_tokens = self.log_prefill_reqs = 0
