# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost-based prefill hold, across DP ranks where they step together.

With DP attention + EP on a MoE model all DP ranks step in lockstep, so a
prefill on any rank slows the step for every rank's running decodes. Each rank
reports a compact `_RankRow` piggybacked on the DP state sync all-reduce; every
rank runs the same deterministic `PrefillHoldPolicy.update` so all ranks hold
or release prefills together without extra RPCs. Anywhere else an engine steps
alone, and its scheduler feeds the policy its own row before each step.

The hold fits an online non-negative 3-parameter mixed-step overhead model
`extra_ms(M, S) = F + a * M + b * S` (fixed overhead, slowest-rank tokens `M`,
total tokens `S`; `F + a * M` on a single rank, where `M == S`), then applies
Online Ski-Rental against the amortizable waste `(F, a)`, with no hold lasting
longer than `T`.
"""

import heapq
import itertools
import math
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Pure-decode step time EWMA time constant, in seconds.
_DEC_TAU_S = 10.0
# Mixed-step exponential forgetting window, in steps.
_FIT_WINDOW = 200.0
# Step periods beyond this multiple of the current estimate are treated as
# stalls until `_MAX_STALL_REJECTS` consecutive samples indicate a regime shift.
_STALL_FACTOR = 3.0
_MAX_STALL_REJECTS = 5
# Cold-start pure-decode samples collected before switching to EWMA.
_DEC_INIT_SAMPLES = 3
# Upper bound on waiting requests inspected per step; those behind are not seen.
_MAX_QUEUE_SCAN = 256
# Periodic summary log interval on DP rank 0, in seconds.
_LOG_INTERVAL_S = 30.0


class _RankRow(NamedTuple):
    """Per-rank state all-gathered each step in `sync_dp_state`."""

    # 1 if a step of this rank finished since its previous row, else 0.
    done: float
    # Seconds a step took. Ranks that step together report `period`, the time
    # between their syncs. A rank that steps alone reports the step it finished,
    # from its scheduling or the previous step's finish if later, which leaves
    # out any time it sat idle.
    step_time: float
    # Seconds since this rank's previous row.
    period: float
    # Prefill tokens that finished step ran, full prefix hits excluded.
    done_tokens: float
    # 1 if the rank has prefill to run (an in-flight prefill, or one of its
    # first `_MAX_QUEUE_SCAN` waiting requests can start), else 0. Full prefix
    # hits alone don't count.
    work: float
    # Prefill tokens the rank would run next step if released; 0 with `work`
    # set means it has prefill but no room to run it.
    x: float
    # Running requests that are decoding.
    decodes: float
    # Requests with prefill left that could run now: in-flight prefills and
    # waiting requests within the free slots, whether or not `x` fits them.
    queued: float


ROW_SIZE = len(_RankRow._fields)


def _solve_3x3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve a regularized 3x3 linear system with partial pivoting.

    Returns None if the system is ill-conditioned.
    """
    col_norms = [max(abs(a[i][k]) for i in range(3)) for k in range(3)]
    m = [
        [a[i][j] + (1e-6 * max(1.0, a[i][i]) if i == j else 0.0) for j in range(3)]
        + [b[i]]
        for i in range(3)
    ]
    for k in range(3):
        if col_norms[k] < 1e-12:
            return None
        p = max(range(k, 3), key=lambda i: abs(m[i][k]))
        piv = m[p][k]
        if abs(piv) < 1e-4 * col_norms[k]:
            return None
        if p != k:
            m[k], m[p] = m[p], m[k]
        for j in range(k, 4):
            m[k][j] /= piv
        for i in range(3):
            if i != k and m[i][k] != 0.0:
                factor = m[i][k]
                for j in range(k, 4):
                    m[i][j] -= factor * m[k][j]
    return [m[0][3], m[1][3], m[2][3]]


class _Cost3D:
    """Online non-negative WLS for `extra_ms(M, S) = F + a * M + b * S`.

    `M = max_r x_r / 1e3` (busiest-rank ktok) and `S = sum_r x_r / 1e3`
    (total ktok across ranks). Uses Huber 3-sigma downweighting and an
    exponential forgetting window of `_FIT_WINDOW` mixed steps.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.a_mat = [[0.0] * 3 for _ in range(3)]
        self.b_vec = [0.0, 0.0, 0.0]
        self.w = 0.0
        self.mean_y = 0.0
        self.f = 0.0
        self.a = 0.0
        self.b = 0.0
        self.sig: float | None = None
        self.s_minus_m_sq = 0.0
        self.has_2d = False
        self.wide_2d = False
        self.has_3d = False

    def predict_ms(self, m_ktok: float, s_ktok: float) -> float:
        return self.f + self.a * m_ktok + self.b * s_ktok

    def _rescale(self, m_bar: float, s_bar: float) -> None:
        """Scale the fit to `mean_y`, preserving its ratios; a zero fit has
        none, so it becomes `F = mean_y`."""
        pred_bar = self.predict_ms(m_bar, s_bar)
        if pred_bar <= 1e-6:
            self.f, self.a, self.b = max(0.0, self.mean_y), 0.0, 0.0
        elif self.mean_y > 0.0:
            scale = self.mean_y / pred_bar
            self.f *= scale
            self.a *= scale
            self.b *= scale

    def update(self, m_ktok: float, s_ktok: float, y_ms: float) -> None:
        y_ms = max(0.0, y_ms)
        err = abs(y_ms - self.predict_ms(m_ktok, s_ktok))
        wt = (
            3.0 * self.sig / err
            if self.sig is not None and err > 3.0 * self.sig and err > 0.0
            else 1.0
        )
        self.sig = err if self.sig is None else 0.95 * self.sig + 0.05 * err

        keep = 1.0 - 1.0 / _FIT_WINDOW
        self.w = keep * self.w + wt
        self.s_minus_m_sq = keep * self.s_minus_m_sq + wt * (s_ktok - m_ktok) ** 2
        phi = (1.0, m_ktok, s_ktok)
        for i in range(3):
            self.b_vec[i] = keep * self.b_vec[i] + wt * phi[i] * y_ms
            for j in range(3):
                self.a_mat[i][j] = keep * self.a_mat[i][j] + wt * phi[i] * phi[j]
        self.mean_y = self.b_vec[0] / self.w

        sol = None
        if self.w >= 4.0 and self.s_minus_m_sq / self.w > 1e-3:
            sol = _solve_3x3(self.a_mat, self.b_vec)

        if sol is not None:
            f, a, b = sol
            if f < 0.0 or a < 0.0 or b < 0.0:
                f, a, b = self._nnls_active_set()
            self.f, self.a, self.b = f, a, b
            self.has_3d = True
            return

        m_bar = self.a_mat[0][1] / self.w
        s_bar = self.a_mat[0][2] / self.w
        if self.has_3d:
            # Steady-state collinearity (e.g. repeated full batches): preserve
            # the learned (F, a, b) ratios and rescale gently to mean_y.
            self._rescale(m_bar, s_bar)
            return

        # A single rank, or before multi-rank variation: 2D (F + a * M) -> 1D (F).
        var_m = self.a_mat[1][1] / self.w - m_bar * m_bar
        # Sizes within ~3% of their mean tell F from a too poorly to replace
        # a fit from wider ones that needed no clipping.
        wide = var_m > 1e-3 * m_bar * m_bar
        if self.w < 2.0 or var_m <= 1e-4 or (self.wide_2d and not wide):
            if self.has_2d:
                self._rescale(m_bar, s_bar)
            else:
                self.f, self.a, self.b = max(0.0, self.mean_y), 0.0, 0.0
            return
        cov_my = self.b_vec[1] / self.w - m_bar * self.mean_y
        a = max(0.0, cov_my / var_m)
        f = self.mean_y - a * m_bar
        if f < 0.0:
            f = 0.0
            a = max(0.0, self.b_vec[1] / max(self.a_mat[1][1], 1e-12))
        self.f, self.a, self.b = f, a, 0.0
        self.has_2d = True
        self.wide_2d = self.wide_2d or (wide and f > 0.0 and a > 0.0)

    def _nnls_active_set(self) -> tuple[float, float, float]:
        """Exact non-negative least squares over 1- and 2-variable subsets."""
        best_obj: float | None = None
        best_c: tuple[float, float, float] | None = None
        for mask in range(1, 7):
            idx = [i for i in range(3) if mask & (1 << i)]
            if len(idx) == 1:
                i0 = idx[0]
                diag = self.a_mat[i0][i0] + 1e-6 * max(1.0, self.a_mat[i0][i0])
                vals = [self.b_vec[i0] / diag]
            else:
                i0, i1 = idx
                a00 = self.a_mat[i0][i0] + 1e-6 * max(1.0, self.a_mat[i0][i0])
                a11 = self.a_mat[i1][i1] + 1e-6 * max(1.0, self.a_mat[i1][i1])
                a01 = self.a_mat[i0][i1]
                det = a00 * a11 - a01 * a01
                if abs(det) < 1e-8 * a00 * a11:
                    continue
                b0, b1 = self.b_vec[i0], self.b_vec[i1]
                vals = [(b0 * a11 - b1 * a01) / det, (a00 * b1 - a01 * b0) / det]
            if any(v < 0.0 for v in vals):
                continue
            cand = [0.0, 0.0, 0.0]
            for i, v in zip(idx, vals):
                cand[i] = v
            obj = sum(
                cand[i]
                * (
                    sum(self.a_mat[i][j] * cand[j] for j in range(3))
                    - 2.0 * self.b_vec[i]
                )
                for i in range(3)
            )
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_c = (cand[0], cand[1], cand[2])
        if best_c is not None:
            return best_c
        return max(0.0, self.mean_y), 0.0, 0.0


class PrefillHoldPolicy:
    """Decides from every DP rank's `_RankRow` whether all ranks hold their
    prefills on the next step; an engine that steps alone is the only rank.

    Its state advances only from the rows, so every rank that feeds `update`
    the same rows reaches the same decision.

    Args:
        max_wait: Longest hold `T` in seconds.
        ttft_weight: Weight of waiting requests' TTFT against running decodes'
            stall time.
        token_budget: Max scheduled tokens per step per rank.
        input_budget: Max model-input tokens per step per rank.
        decode_tokens_per_req: Scheduled tokens a running decode request uses.
        draft_slots_per_req: Extra input-budget slots a request reserves for
            drafting.
        log_stats: Whether to log a periodic summary.

    """

    def __init__(
        self,
        max_wait: float,
        ttft_weight: float,
        token_budget: int,
        input_budget: int,
        decode_tokens_per_req: int = 1,
        draft_slots_per_req: int = 0,
        log_stats: bool = False,
    ) -> None:
        self.max_wait = max_wait
        self.ttft_weight = ttft_weight
        self.token_budget = token_budget
        self.input_budget = input_budget
        self.decode_tokens_per_req = decode_tokens_per_req
        self.draft_slots_per_req = draft_slots_per_req
        self.log_stats = log_stats
        self.hold = False

        self._cost = _Cost3D()
        self._t_dec: float | None = None
        self._t_dec_init: list[float] = []
        self._t_dec_warm = False
        self._t_dec_at = 0.0
        self._t_dec_rejects = 0
        self._mix_rejects = 0
        self._mix_fast = 0
        self._num_ranks: int | None = None
        self._clock = 0.0
        # How long the current hold has lasted, or None when not holding.
        self._held: float | None = None
        self._rent = 0.0
        self._prev_queued = 0.0
        self._skip_sample = True
        self._reasons: dict[str, int] = {}
        self._logged_at = 0.0

    def _clear_hold(self) -> None:
        self.hold = False
        self._held = None
        self._rent = 0.0
        self._prev_queued = 0.0

    def reset(self) -> None:
        """Called when all ranks go idle."""
        self._clear_hold()
        self._skip_sample = True

    def prefill_budget(self, decodes: float) -> int:
        """Token budget left for prefill after `decodes` running decode requests."""
        d = int(decodes)
        tok_left = self.token_budget - d * self.decode_tokens_per_req
        inp_left = (
            self.input_budget
            - d * (self.decode_tokens_per_req + self.draft_slots_per_req)
            - self.draft_slots_per_req
        )
        return max(0, min(tok_left, inp_left))

    def update(self, rows: Sequence[Sequence[float]]) -> str:
        """Advance global state with all ranks' rows and set `hold`.

        Returns:
            Reason string (`wait` or `idle` hold; all other reasons release).

        """
        if not rows or any(
            len(r) != ROW_SIZE or any(not math.isfinite(v) for v in r) for r in rows
        ):
            self._clear_hold()
            self._reasons["invalid"] = self._reasons.get("invalid", 0) + 1
            return "invalid"

        num_ranks = len(rows)
        if self._num_ranks is not None and num_ranks != self._num_ranks:
            self._cost.reset()
            self._t_dec = None
            self._t_dec_init.clear()
            self._t_dec_warm = False
            self._t_dec_rejects = 0
            self._mix_rejects = 0
            self._mix_fast = 0
        self._num_ranks = num_ranks

        parsed = [_RankRow(*r) for r in rows]
        period = sum(r.period for r in parsed) / num_ranks
        self._clock += period
        self._learn(parsed)

        if self._held is not None:
            # With async scheduling a released step finishes after the next hold
            # has started. Count it as one decode step: a long prefill must not
            # use up the hold, but every decision to wait has to advance it.
            ran_prefill = any(r.done_tokens > 0.0 for r in parsed)
            held = (self._t_dec or 0.0) if ran_prefill else period
            self._held += held
            self._rent += self.ttft_weight * self._prev_queued * held

        reason = self._decide(parsed)
        self.hold = reason in ("wait", "idle")
        if reason == "wait":
            if self._held is None:
                self._held = 0.0
            self._prev_queued = sum(r.queued for r in parsed)
        else:
            self._held = None
            self._rent = 0.0
            self._prev_queued = 0.0
        if self.log_stats:
            self._log(reason)
        return reason

    def _learn(self, rows: list[_RankRow]) -> None:
        if self._skip_sample:
            self._skip_sample = False
            return
        step = sum(r.step_time for r in rows) / len(rows)
        if step <= 0.0 or not any(r.done for r in rows):
            return
        max_tok = max(r.done_tokens for r in rows)
        if max_tok > 0.0:
            if self._t_dec is None:
                return
            m_ktok = max_tok / 1e3
            s_ktok = sum(r.done_tokens for r in rows) / 1e3
            extra_s = self._cost.predict_ms(m_ktok, s_ktok) / 1e3
            # Whole steps this much shorter than the extra time predicted, this
            # many in a row: the fit is off (it began on warmup steps, say).
            if _STALL_FACTOR * step < extra_s:
                self._mix_fast += 1
                if self._mix_fast >= _MAX_STALL_REJECTS:
                    self._mix_fast = 0
                    self._cost.reset()
            else:
                self._mix_fast = 0
            if self._cost.w < 1.0 or step < _STALL_FACTOR * (self._t_dec + extra_s):
                self._mix_rejects = 0
                self._cost.update(m_ktok, s_ktok, (step - self._t_dec) * 1e3)
            else:
                self._mix_rejects += 1
                if self._mix_rejects >= _MAX_STALL_REJECTS:
                    self._mix_rejects = 0
                    self._cost.update(m_ktok, s_ktok, (step - self._t_dec) * 1e3)
            return

        if not self._t_dec_warm:
            self._t_dec_init.append(step)
            ordered = sorted(self._t_dec_init)
            # Index (n - 1) // 2 takes min on sample 2 (drops compile spike)
            # and median on sample 3.
            self._t_dec = ordered[(len(ordered) - 1) // 2]
            self._t_dec_at = self._clock
            if len(self._t_dec_init) >= _DEC_INIT_SAMPLES:
                self._t_dec_warm = True
                self._t_dec_init.clear()
        elif self._t_dec is not None and step < _STALL_FACTOR * self._t_dec:
            self._t_dec_rejects = 0
            w = math.exp(-(self._clock - self._t_dec_at) / _DEC_TAU_S)
            self._t_dec = w * self._t_dec + (1.0 - w) * step
            self._t_dec_at = self._clock
        else:
            self._t_dec_rejects += 1
            if self._t_dec_rejects >= _MAX_STALL_REJECTS:
                self._t_dec = step
                self._t_dec_at = self._clock
                self._t_dec_rejects = 0

    def _decide(self, rows: list[_RankRow]) -> str:
        decodes = sum(r.decodes for r in rows)
        if decodes == 0.0:
            return "no_decode"
        if self._t_dec is None or self._cost.w < 1.0:
            return "cold"
        # Mirror scheduler.py's per-rank no-decode exemption: if any rank will
        # run a prefill anyway, release all ranks to piggyback on the step.
        if any(r.decodes == 0.0 and r.x > 0.0 for r in rows):
            return "no_local_decode"

        avail = [r for r in rows if not (r.work > 0.0 and r.x == 0.0)]
        n_avail = len(avail)
        if n_avail == 0:
            return "blocked"

        t_dec = self._t_dec
        c = self._cost
        if not any(r.work for r in rows):
            m_typ = c.a_mat[0][1] / c.w if c.w > 0.0 else 0.0
            amort_ms = (
                (c.f + c.a * m_typ) * (1.0 - 1.0 / n_avail) if n_avail > 1 else c.f
            )
            if 0.5 * decodes * (amort_ms / 1e3) > self.ttft_weight * t_dec:
                return "idle"
            return "nothing"

        if sum(r.x for r in rows) == 0.0:
            return "blocked"

        m_ktok = max(r.x for r in rows) / 1e3
        s_ktok = sum(r.x for r in rows) / 1e3
        h = self.max_wait - (self._held or 0.0)
        if h <= 0.0:
            return "deadline"

        avail_budget_ktok = sum(self.prefill_budget(r.decodes) for r in avail) / 1e3
        f_waste = (
            c.f * max(0.0, 1.0 - s_ktok / avail_budget_ktok)
            if avail_budget_ktok > 0.0
            else 0.0
        )
        a_waste = c.a * max(0.0, m_ktok - s_ktok / n_avail)
        # Factor 0.5 aligns default ttft_weight=1.0 with the E2E optimum.
        buy_cost = 0.5 * decodes * (f_waste + a_waste) / 1e3
        wait = min(t_dec, h)
        queued = sum(r.queued for r in rows)
        if self._rent + self.ttft_weight * queued * wait < buy_cost:
            return "wait"
        return "cost"

    def _log(self, reason: str) -> None:
        self._reasons[reason] = self._reasons.get(reason, 0) + 1
        if self._clock - self._logged_at < _LOG_INTERVAL_S:
            return
        self._logged_at = self._clock
        c = self._cost
        logger.info(
            "Prefill hold: %s | t_dec=%.1fms F=%.1fms a=%.1fms/ktok "
            "b=%.1fms/ktok w=%.0f",
            " ".join(f"{k}={v}" for k, v in sorted(self._reasons.items())),
            (self._t_dec or 0.0) * 1e3,
            c.f,
            c.a,
            c.b,
            c.w,
        )
        self._reasons = {}


class PrefillHold:
    """Holds a scheduler's prefills as `PrefillHoldPolicy` decides.

    Reports what this rank's scheduler would prefill next as its `_RankRow`,
    and takes the decision on every rank's rows. Where DP ranks step together
    the DP engine core drives both each step through the DP state sync;
    otherwise (`local`) the scheduler does before each step.

    Args:
        scheduler: The scheduler whose queues and configuration the hold reads.

    """

    def __init__(self, scheduler: "Scheduler") -> None:
        config = scheduler.scheduler_config
        spec = scheduler.vllm_config.speculative_config
        self._scheduler = scheduler
        self.policy = PrefillHoldPolicy(
            max_wait=config.prefill_hold_max_wait,
            ttft_weight=config.prefill_hold_ttft_weight,
            token_budget=scheduler.max_num_scheduled_tokens,
            input_budget=config.max_num_batched_tokens,
            decode_tokens_per_req=1 + scheduler.num_spec_tokens,
            draft_slots_per_req=(
                spec.max_num_new_slots_for_drafting if spec is not None else 0
            ),
            log_stats=scheduler.parallel_config.data_parallel_rank == 0,
        )
        self.hold = False
        # Only a MoE model's DP ranks share a hold, through the DP engine
        # core's state sync; a dense model's ranks are each set to DP size 1.
        self.local = scheduler.parallel_config.data_parallel_size == 1

        self._last_sync: float | None = None
        # `(output, prefill_tokens, scheduled_at)` of scheduled steps awaiting
        # their output; when the last step finished; and the prefill tokens and
        # duration of the last finished step not yet reported.
        self._pending: deque[tuple[SchedulerOutput, int, float]] = deque()
        self._last_finish: float | None = None
        self._done_tokens: int | None = None
        self._done_time = 0.0

    def on_scheduled(
        self,
        output: "SchedulerOutput",
        requests: Mapping[str, "Request"],
        scheduled_at: float,
    ) -> None:
        """Records a scheduled step's prefill tokens and when `schedule` began.

        Must run before the scheduler advances `num_computed_tokens`, so that
        `is_prefill_chunk` reflects the pre-step state.
        """
        if output.total_num_scheduled_tokens == 0:
            return
        num_scheduled = output.num_scheduled_tokens
        tokens = 0
        for new in output.scheduled_new_reqs:
            request = requests[new.req_id]
            # A full prefix hit has 1 token left and is never held; spec
            # decode may pad the step it runs in.
            if request.num_tokens - request.num_computed_tokens > 1:
                tokens += num_scheduled[new.req_id]
        for req_id in output.scheduled_cached_reqs.req_ids:
            if requests[req_id].is_prefill_chunk:
                tokens += num_scheduled[req_id]
        self._pending.append((output, tokens, scheduled_at))

    def on_step_finished(self, output: "SchedulerOutput") -> None:
        """Marks a step recorded by `on_scheduled` as finished and times it.

        A step scheduled while the previous one ran starts when that one
        finishes; any other starts when scheduled, which keeps the time the
        engine sat idle before it out of its duration.
        """
        for i, (pending, tokens, scheduled_at) in enumerate(self._pending):
            if pending is output:
                for _ in range(i + 1):
                    self._pending.popleft()
                now = time.monotonic()
                started = scheduled_at
                if self._last_finish is not None:
                    started = max(started, self._last_finish)
                self._last_finish = now
                self._done_tokens = tokens
                self._done_time = now - started
                return

    def local_row(self) -> _RankRow:
        """This rank's row for the next all-gather."""
        sched = self._scheduler
        now = time.monotonic()
        period = 0.0 if self._last_sync is None else now - self._last_sync
        self._last_sync = now

        done = done_tokens = 0.0
        step_time = 0.0 if self.local else period
        if self._done_tokens is not None:
            done = 1.0
            if self.local:
                step_time = self._done_time
            done_tokens = float(self._done_tokens)
            self._done_tokens = None

        # HiSparse also tracks async KV loads parked in kv_holding_waiting.
        chunks = [
            r for r in sched._inflight_prefills if r.status == RequestStatus.RUNNING
        ]
        num_running, num_waiting = sched.get_request_counts()
        decodes = float(max(0, len(sched.running) - len(chunks)))
        if not chunks and next(self._startable_waiting(), None) is None:
            return _RankRow(
                done, step_time, period, done_tokens, 0.0, 0.0, decodes, 0.0
            )

        budget = self.policy.prefill_budget(decodes)
        if budget <= 0:
            return _RankRow(
                done, step_time, period, done_tokens, 1.0, 0.0, decodes, 0.0
            )

        # Per-request prefill token cap for the next step (0 = uncapped).
        cap = sched._effective_long_prefill_threshold(num_running + num_waiting)
        x = queued = 0
        work = 0.0
        for remaining in self._prefill_queue(chunks):
            work = 1.0
            if remaining is None:
                break
            if x < budget:
                step_cap = min(remaining, cap) if cap > 0 else remaining
                x += min(step_cap, budget - x)
            queued += 1
        return _RankRow(
            done,
            step_time,
            period,
            done_tokens,
            work,
            float(x),
            decodes,
            float(queued),
        )

    def _prefill_queue(self, chunks: list["Request"]) -> Iterator[int | None]:
        """Yield queued requests' tokens left to prefill in admission order,
        then `None` if slots or KV blocks run out."""
        for req in sorted(chunks, key=lambda r: r.arrival_time):
            remaining = req.num_tokens - req.num_computed_tokens
            if remaining > 0:
                yield remaining
        sched = self._scheduler
        num_prefill_tokens = sched.prefill_estimator.num_prefill_tokens
        # Free KV blocks if the last release stopped for lack of them.
        free = (
            sched.kv_cache_manager.get_num_free_blocks()
            - sched._inflight_prefill_reserved_blocks()
            if sched.prefill_kv_stopped
            else None
        )
        # Sessions waiting for their next streaming input keep their slots.
        slots = sched.max_num_active_reqs - sched.num_waiting_for_streaming_input
        slots -= len(sched.running)
        for req in self._startable_waiting():
            if slots <= 0:
                break
            slots -= 1
            remaining = num_prefill_tokens(req)
            if free is not None:
                free -= self._num_blocks_to_admit(req, req.num_tokens - remaining)
                if free < 0:
                    break
            # Full prefix hits leave 1 token, which the scheduler never defers.
            if remaining > 1:
                yield remaining
        else:
            return
        yield None

    def _startable_waiting(self) -> Iterator["Request"]:
        """Those of the first `_MAX_QUEUE_SCAN` waiting requests that can start
        now, in the order `schedule` admits them: `kv_holding_waiting` first,
        then `waiting` and `async_kv_waiting` merged as `_next_waiting_queue`
        picks."""
        sched = self._scheduler
        merged = heapq.merge(
            sched.waiting,
            sched.async_kv_waiting,
            key=None
            if sched.policy == SchedulingPolicy.PRIORITY
            else lambda r: r.arrival_time,
        )
        head = itertools.islice(
            itertools.chain(sched.kv_holding_waiting, merged), _MAX_QUEUE_SCAN
        )
        return filter(sched._can_start_waiting, head)

    def _num_blocks_to_admit(self, request: "Request", cached_tokens: int) -> int:
        """Roughly the KV blocks a waiting request needs to be admitted: those
        of its full sequence it lacks, less its prefix hit's share."""
        blocks = self._scheduler._request_remaining_blocks(request)
        if request.num_computed_tokens or not cached_tokens:
            return blocks
        return blocks - blocks * cached_tokens // max(request.num_tokens, 1)

    def on_dp_sync(self, rows: Sequence[Sequence[float]], idle: bool) -> None:
        """Apply all ranks' rows from a DP state sync, resetting if all idle."""
        self.policy.update(rows)
        self.hold = self.policy.hold
        if idle:
            self.reset()

    def update_local(self) -> None:
        """Decide from this rank's row alone, as a DP state sync would."""
        self.policy.update([self.local_row()])
        self.hold = self.policy.hold

    def reset(self) -> None:
        """Called when every rank goes idle, so that ranks that step together
        do not time the idle gap as a step."""
        self.policy.reset()
        self._pending.clear()
        self._done_tokens = None
        self.hold = False
