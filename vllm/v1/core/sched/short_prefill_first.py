# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short-prefill-first admission (`VLLM_SHORT_PREFILL_FIRST`).

Under chunked prefill, a few long prompts without a cached prefix can take the
whole step token budget for many steps, so a request with only a short prefill
left (for example a prefix-cache or KV-connector hit) cannot even start. Each
step, before the RUNNING pass, this policy:

- moves plain WAITING requests whose estimated uncached prefill is at most
  `short_tokens` ahead of the others within the first `WINDOW` of the queue,
  shortest first; a request that has waited `MAX_WAIT_S` goes ahead of them;
- moves RUNNING requests with a short prefill left ahead of the others; and
- returns a token reserve, min(`reserve_fraction` x budget, prefill tokens of
  those short requests), that long RUNNING prefill chunks leave for the WAITING
  pass. Budget the WAITING pass does not use goes back to the shortened chunks
  through the leftover budget fill (`VLLM_LONG_PREFILL_FILL_BUDGET`).

The estimate uses the queue state and prompt and cached lengths only.
"""

import itertools
import os
import time
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

WINDOW = 64
MAX_WAIT_S = 120.0


class ShortPrefillFirst:
    def __init__(
        self,
        short_tokens: int = 0,
        reserve_fraction: float = 0.5,
        count_async_loads: bool = False,
    ):
        self.short_tokens = short_tokens
        self.reserve_fraction = reserve_fraction
        # also reserve for short requests waiting on an async store
        # load (async_kv_waiting), as the reference tree does with early store loads.
        self.count_async_loads = count_async_loads
        # Estimates that no longer change: the connector's hit is known.
        self._uncached: dict[str, int] = {}
        # Observability (VLLM_K31_PF_LOG_S=<s>): one
        # "k31 short-first on:steps=..,reserve_tok=..,reordered=..,cut=.." line
        # per engine per <s> seconds. Counters only; no effect on the policy.
        self.log_s = _log_s()
        self._last_log = time.monotonic()
        self._stats = [0, 0, 0, 0]  # steps, reserve tokens, reordered, cut

    def describe(self) -> str:
        """The reference boot line's config text (ShortFirstConfig repr)."""
        return (
            f"ShortFirstConfig(short_tokens={self.short_tokens}, "
            f"reserve_frac={self.reserve_fraction}, age_s={MAX_WAIT_S}, "
            f"window={WINDOW}), count_async_loads={self.count_async_loads}"
        )

    def record_step(self, reserve: int, cut: int, logger) -> None:
        """Count one step that ran the policy (`reserve`: tokens reserved for
        the WAITING pass; `cut`: RUNNING chunks the reserve shortened) and log
        the paced stat line."""
        st = self._stats
        st[0] += 1
        st[1] += reserve
        st[3] += cut
        if self.log_s <= 0:
            return
        now = time.monotonic()
        if now - self._last_log < self.log_s:
            return
        self._last_log = now
        logger.info(
            "k31 short-first on:steps=%d,reserve_tok=%d,reordered=%d,cut=%d", *st
        )
        self._stats = [0, 0, 0, 0]

    @classmethod
    def from_env(cls, cache_aware_admission_window: int) -> "ShortPrefillFirst":
        # VLLM_K31_PF_SHORT_FIRST=<S>[:<frac>] (the older name)
        # is read when VLLM_SHORT_PREFILL_FIRST is unset; same policy.
        k31_value = os.environ.get("VLLM_K31_PF_SHORT_FIRST", "")
        value = envs.VLLM_SHORT_PREFILL_FIRST or k31_value
        if value in ("0", "off", "false"):
            value = ""
        tokens, _, fraction = value.partition(":")
        fraction = fraction.partition(":")[0]
        if not tokens:
            return cls()
        if cache_aware_admission_window:
            raise ValueError(
                "VLLM_SHORT_PREFILL_FIRST and cache_aware_admission_window both "
                "reorder the waiting queue; set only one."
            )
        # The reference policy (selected by its env name, or with the early
        # store-load env) also reserves for store hits in async_kv_waiting.
        count_async = (
            not envs.VLLM_SHORT_PREFILL_FIRST and bool(k31_value)
        ) or _early_issue()
        return cls(int(tokens), float(fraction) if fraction else 0.5, count_async)

    @property
    def enabled(self) -> bool:
        return self.short_tokens > 0

    def is_long_prefill(self, request: Request) -> bool:
        return (
            request.num_computed_tokens < request.num_prompt_tokens
            and request.num_tokens - request.num_computed_tokens > self.short_tokens
        )

    def _estimate_uncached(self, scheduler: "Scheduler", request: Request) -> int:
        if (uncached := self._uncached.get(request.request_id)) is not None:
            return uncached
        cached = scheduler.kv_cache_manager.get_num_cached_tokens(request)
        connector = scheduler.connector
        external = (
            0 if connector is None else connector.peek_num_external_hit_tokens(request)
        )
        uncached = request.num_tokens - max(cached, external or 0)
        if external is not None:
            self._uncached[request.request_id] = uncached
        return uncached

    def _key(self, scheduler: "Scheduler", request: Request, i: int, now: float):
        """Sort key of a plain WAITING request: aged (0, short or long) < short
        (1, by uncached tokens) < long (2); ties keep queue order. Without the
        age bound on shorts, a steady flow of shorter ones starves the longer."""
        uncached = self._estimate_uncached(scheduler, request)
        short = uncached if uncached <= self.short_tokens else None
        if now - request.arrival_time >= MAX_WAIT_S:
            return (0, i), short
        return ((2, i) if short is None else (1, short, i)), short

    def _reorder_head(
        self,
        scheduler: "Scheduler",
        queue,
        live: set[str],
        now: float,
        count_reserve: bool,
    ) -> int:
        """Short-first reorder of `queue`'s first WINDOW entries (plain
        WAITING requests with no computed tokens move; others keep their slots).
        Returns the uncached tokens of its short requests when count_reserve."""
        head = list(itertools.islice(queue, WINDOW))
        slots = [
            i
            for i, r in enumerate(head)
            if r.status == RequestStatus.WAITING and not r.num_computed_tokens
        ]
        reserve = 0
        keys: dict[int, tuple] = {}
        for i in slots:
            live.add(head[i].request_id)
            keys[i], uncached = self._key(scheduler, head[i], i, now)
            if uncached is not None and count_reserve:
                reserve += uncached
        order = sorted(slots, key=keys.__getitem__)
        if order != slots and scheduler.policy == SchedulingPolicy.FCFS:
            self._stats[2] += sum(a != b for a, b in zip(slots, order))
            reordered = list(head)
            for slot, source in zip(slots, order):
                reordered[slot] = head[source]
            queue.remove_requests(head)
            for request in reversed(reordered):
                queue.prepend_request(request)
        return reserve

    def head_rank(self, scheduler: "Scheduler", request: Request) -> int:
        """Rank of a queue head for the choice between `waiting` and
        async_kv_waiting (same classes as the in-queue keys; lower goes first;
        3 = not a plain new request: the caller compares by arrival only)."""
        if request.status != RequestStatus.WAITING or request.num_computed_tokens:
            return 3
        return self._key(scheduler, request, 0, time.time())[0][0]

    def prepare_step(self, scheduler: "Scheduler", token_budget: int) -> int:
        """Reorder the RUNNING list and the head of the WAITING queue, and
        return the token reserve for the WAITING pass."""
        if not self.enabled:
            return 0
        reserve = 0
        running = scheduler.running
        short = [
            not self.is_long_prefill(r) and r.num_computed_tokens < r.num_prompt_tokens
            for r in running
        ]
        if any(short):
            running[:] = [r for r, s in zip(running, short) if s] + [
                r for r, s in zip(running, short) if not s
            ]
        # LOADWALL (count_async_loads): with early store loads, hits
        # wait in async_kv_waiting / load as WAITING_FOR_REMOTE_KVS instead of
        # sitting in `waiting`, so their compute is reserved too, or running
        # prefills take the reserve and the loaded hits wait for compute.
        early_issue = self.count_async_loads
        # A finished KV load holds its blocks and is admitted first.
        for request in scheduler.kv_holding_waiting:
            remaining = request.num_tokens - request.num_computed_tokens
            if (
                request.status == RequestStatus.WAITING
                or (
                    early_issue
                    and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                    and request.num_computed_tokens > 0
                )
            ) and 0 < remaining <= self.short_tokens:
                reserve += remaining
        # Reorder the head windows of both new-request queues. With
        # the Mooncake store's start_loads_when_full (R2's P), new arrivals and
        # store misses wait in async_kv_waiting, not in `waiting`; the reference tree keeps
        # them in `waiting` (only confirmed early-issue hits move), so reordering
        # only `waiting` would leave most P arrivals first-come-first-served.
        # Reserve for async_kv_waiting shorts only with count_async_loads (as
        # before); `waiting` shorts are always reserved.
        live: set[str] = set()
        now = time.time()
        reserve += self._reorder_head(
            scheduler, scheduler.waiting, live, now, count_reserve=True
        )
        if scheduler.async_kv_waiting:
            reserve += self._reorder_head(
                scheduler,
                scheduler.async_kv_waiting,
                live,
                now,
                count_reserve=early_issue,
            )
        self._uncached = {
            rid: est for rid, est in self._uncached.items() if rid in live
        }
        return min(reserve, int(self.reserve_fraction * token_budget))


def _log_s() -> float:
    try:
        return float(os.environ.get("VLLM_K31_PF_LOG_S", "0") or 0)
    except ValueError:
        return 0.0


def _early_issue() -> bool:
    """Whether early store loads keep store hits out of `waiting`
    (VLLM_K31_STORE_EARLY_ISSUE, KV lane)."""
    try:
        v = os.environ.get("VLLM_K31_STORE_EARLY_ISSUE", "0").split(":")[0]
        return int(v or 0) > 0
    except ValueError:
        return False


def early_issue_scan_cap() -> int:
    """eiscan: per-step cap on async_kv_waiting entries examined on
    loads-only passes; 0 = unbounded (SA behaviour). VLLM_K31_ASYNC_SCAN_CAP
    overrides; otherwise the scan of VLLM_K31_STORE_EARLY_ISSUE=<scan>[:...]
    (empty scan = 64, "0"/unset = off)."""
    v = os.environ.get("VLLM_K31_ASYNC_SCAN_CAP", "").strip()
    if v:
        try:
            return max(int(v), 0)
        except ValueError:
            return 0
    v = os.environ.get("VLLM_K31_STORE_EARLY_ISSUE", "").strip()
    if not v or v == "0":
        return 0
    head = v.split(":")[0]
    try:
        return max(int(head), 0) if head else 64
    except ValueError:
        return 0
