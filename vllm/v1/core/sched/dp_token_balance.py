# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-synchronized prefill token budget (``VLLM_PREFILL_DP_TOKEN_BALANCE``).

A prefill engine with data parallelism and expert parallelism runs every DP
rank's forward together: the MoE dispatch / combine is a collective over the EP
group, and ranks without work run a dummy batch. The rank with the most tokens
therefore sets every rank's step time. With ``VLLM_PREFILL_DP_TOKEN_BALANCE=1``
the DP engine cores exchange, once per lockstep iteration, how many tokens each
could schedule next (``estimate_schedulable_tokens``), and every rank caps its
next step at

    budget = min(mnbt, max(floor, roundup(slack * mean_r(min(demand_r, mnbt)),
                                          round)))

(mnbt: ``max_num_scheduled_tokens``), so the fullest rank no longer runs far
past the mean. ``VLLM_PREFILL_DP_TOKEN_BALANCE=log`` exchanges and logs the
same numbers without capping (a measurement arm). Unset or ``0``: no exchange,
the scheduler is unchanged.

Exchange: one SUM all-reduce of ``2 x dp_size`` int64 (each rank's demand and
the tokens it scheduled in its last step) over the DP engine cores' CPU group,
in ``DPEngineCoreProc._has_global_unfinished_reqs``. Every rank reaches that
call exactly once per iteration of a running wave (a rank with nothing to
schedule runs its dummy batch first), the invariant the DP state sync already
relies on, so no rank can skip the exchange and a rank with no work reports 0.
The budget is cleared when the wave ends, so a new wave's first step is
uncapped.

Progress (no starvation): the budget never drops below ``floor`` =
``max(VLLM_PREFILL_DP_TOKEN_BALANCE_MIN_TOKENS, cache block size)`` (capped at
mnbt). No chunk ever exceeds the budget; requests keep their FCFS order, and
since ``floor`` is at least one cache block, the first request the scheduler
visits in a step (the oldest running one) can always take a block-aligned
chunk, so every request keeps advancing. Chunked prefill is unchanged: a capped
rank's remaining tokens stay queued as the next chunk.
"""

import math
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_PREFILL_DP_TOKEN_BALANCE"


def balance_mode() -> str | None:
    """Return "cap", "log" or None (off)."""
    mode = envs.VLLM_PREFILL_DP_TOKEN_BALANCE.strip().lower()
    if mode in ("1", "true", "cap"):
        return "cap"
    if mode == "log":
        return "log"
    return None


def compute_budget(
    demands: list[int], max_tokens: int, slack: float, floor: int, round_to: int
) -> int:
    """The step's token budget, identical on every rank (same inputs)."""
    mean = sum(min(max(d, 0), max_tokens) for d in demands) / max(len(demands), 1)
    budget = math.ceil(slack * mean / round_to) * round_to
    return min(max_tokens, max(floor, budget))


def estimate_schedulable_tokens(sched: Any, cap: int, statuses: Any = None) -> int:
    """Tokens the scheduler could schedule in its next step, at most ``cap``.

    Running requests count their remaining tokens (the scheduler's own
    ``num_new_tokens``). Waiting requests count only when they could be admitted
    now: a remote KV load in flight or another
    blocked status counts 0; a request whose KV load finished, or that was
    preempted or resumed, counts its remaining tokens; a request not yet looked
    up counts the running mean of the tokens new requests computed after
    their prefix-cache hit (its prompt length until the first observation).
    Admission is bounded by the free active-request slots.
    """
    if statuses is None:
        from vllm.v1.request import RequestStatus as statuses
    waiting, preempted = statuses.WAITING, statuses.PREEMPTED
    remote = statuses.WAITING_FOR_REMOTE_KVS

    total = 0
    for req in sched.running:
        total += max(
            0,
            req.num_tokens_with_spec
            + req.num_output_placeholders
            - req.num_computed_tokens,
        )
        if total >= cap:
            return cap
    slots = (
        getattr(sched, "max_num_active_reqs", sched.max_num_running_reqs)
        - len(sched.running)
        - getattr(sched, "num_waiting_for_streaming_input", 0)
    )
    if slots <= 0:
        return total
    finished_recving = sched.finished_recving_kv_req_ids
    new_req_tokens = getattr(sched, "_dp_new_req_tokens_ema", None)
    for queue in (sched.kv_holding_waiting, sched.waiting):
        for req in queue:
            status = req.status
            if status == remote:
                if req.request_id not in finished_recving:
                    continue
                remaining = req.num_tokens - req.num_computed_tokens
            elif status != waiting and status != preempted:
                continue
            elif req.num_computed_tokens > 0:
                remaining = req.num_tokens - req.num_computed_tokens
            elif new_req_tokens is None:
                remaining = req.num_tokens
            else:
                remaining = min(req.num_tokens, int(new_req_tokens))
            if remaining <= 0:
                continue
            total += remaining
            if total >= cap:
                return cap
            slots -= 1
            if slots <= 0:
                return total
    return total


def observe_new_request_tokens(sched: Any, tokens: int) -> None:
    """Running mean of the tokens a new request computes after its hit."""
    ema = sched._dp_new_req_tokens_ema
    sched._dp_new_req_tokens_ema = (
        float(tokens) if ema is None else ema + 0.05 * (tokens - ema)
    )


class DPTokenBalancer:
    """Per DP engine core: the per-iteration exchange and the budget it sets."""

    def __init__(
        self,
        *,
        dp_rank: int,
        dp_size: int,
        max_tokens: int,
        block_size: int,
        cap: bool,
        all_reduce: Any,
    ) -> None:
        self.dp_rank, self.dp_size = dp_rank, dp_size
        self.max_tokens = max_tokens
        self.cap = cap
        self.slack = envs.VLLM_PREFILL_DP_TOKEN_BALANCE_SLACK
        self.round_to = max(1, envs.VLLM_PREFILL_DP_TOKEN_BALANCE_ROUND)
        self.floor = min(
            max_tokens,
            max(envs.VLLM_PREFILL_DP_TOKEN_BALANCE_MIN_TOKENS, block_size, 1),
        )
        self.log_steps = max(1, envs.VLLM_PREFILL_DP_TOKEN_BALANCE_LOG_STEPS)
        self._all_reduce = all_reduce
        self._group: Any = None
        self._reset_stats()

    @classmethod
    def maybe_create(cls, core: Any) -> "DPTokenBalancer | None":
        mode = balance_mode()
        if mode is None:
            return None
        vllm_config = core.vllm_config
        parallel_config = vllm_config.parallel_config
        kv_transfer_config = vllm_config.kv_transfer_config
        sched = getattr(core, "scheduler", None)
        reason = None
        if parallel_config.data_parallel_size <= 1:
            reason = "data_parallel_size is 1"
        elif not parallel_config.enable_expert_parallel:
            reason = "expert parallelism is off (DP ranks do not run in lockstep)"
        elif (
            kv_transfer_config is not None
            and kv_transfer_config.kv_role == "kv_consumer"
        ):
            reason = "decode (kv_consumer) engine"
        elif sched is None or not hasattr(sched, "dp_token_budget"):
            reason = "scheduler has no DP token budget hook"
        elif getattr(core, "dp_group", None) is None:
            reason = "no DP process group"
        if reason is not None:
            logger.info("prefill DP token budget: off (%s).", reason)
            return None

        from vllm.distributed.utils import cpu_all_reduce_

        dp_group = core.dp_group
        timeout = parallel_config.cpu_distributed_timeout

        def all_reduce(tensor: torch.Tensor) -> None:
            cpu_all_reduce_(tensor, balancer._group, timeout=timeout)

        block_size = 0
        if getattr(sched, "need_mamba_block_aligned_split", False):
            block_size = sched.cache_config.block_size
        balancer = cls(
            dp_rank=dp_group.rank(),
            dp_size=dp_group.size(),
            max_tokens=sched.max_num_scheduled_tokens,
            block_size=block_size,
            cap=mode == "cap",
            all_reduce=all_reduce,
        )
        balancer._group = dp_group
        sched._dp_balance_on = True
        logger.info(
            "prefill DP token budget: %s on DP rank %d/%d (max_num_scheduled_tokens "
            "%d, slack %.2f, floor %d, round %d, log every %d steps).",
            "cap" if balancer.cap else "measure only (log)",
            balancer.dp_rank,
            balancer.dp_size,
            balancer.max_tokens,
            balancer.slack,
            balancer.floor,
            balancer.round_to,
            balancer.log_steps,
        )
        return balancer

    def step(self, core: Any) -> int:
        """Exchange this rank's demand; set the scheduler's next-step budget."""
        group = getattr(core, "dp_group", None)
        if group is not None and group is not self._group:
            # The DP group was rebuilt (elastic EP reconfiguration).
            self._group = group
            self.dp_rank, self.dp_size = group.rank(), group.size()
        return self.exchange(core.scheduler)

    def exchange(self, sched: Any) -> int:
        demand = estimate_schedulable_tokens(sched, self.max_tokens)
        scheduled = sched._dp_last_scheduled_tokens
        sched._dp_last_scheduled_tokens = 0
        vec = torch.zeros(2 * self.dp_size, dtype=torch.int64)
        vec[self.dp_rank] = demand
        vec[self.dp_size + self.dp_rank] = scheduled
        self._all_reduce(vec)
        values = vec.tolist()
        demands, last_scheduled = values[: self.dp_size], values[self.dp_size :]
        budget = compute_budget(
            demands, self.max_tokens, self.slack, self.floor, self.round_to
        )
        if self.cap:
            sched.dp_token_budget = budget if budget < self.max_tokens else None
        if self._record(demands, last_scheduled, budget, demand):
            self._log(sched)
            self._reset_stats()
        return budget

    def end_wave(self, core: Any) -> None:
        core.scheduler.dp_token_budget = None

    def _reset_stats(self) -> None:
        self.steps = 0
        self.engaged = 0
        self.trimmed_here = 0
        self.budget_sum = 0
        self.demand_mean_sum = self.demand_max_sum = 0.0
        self.sched_mean_sum = self.sched_max_sum = 0.0

    def _record(
        self, demands: list[int], scheduled: list[int], budget: int, mine: int
    ) -> bool:
        """Accumulate one step; True when the periodic line is due."""
        self.steps += 1
        self.budget_sum += budget
        if budget < self.max_tokens:
            self.engaged += 1
            if mine > budget:
                self.trimmed_here += 1
        capped = [min(d, self.max_tokens) for d in demands]
        if max(capped) > 0:
            self.demand_mean_sum += sum(capped) / len(capped)
            self.demand_max_sum += max(capped)
        if max(scheduled) > 0:
            self.sched_mean_sum += sum(scheduled) / len(scheduled)
            self.sched_max_sum += max(scheduled)
        return self.steps >= self.log_steps

    def summary(self, sched_ema: float | None = None) -> str:
        def ratio(a: float, b: float) -> str:
            return f"{a / b:.3f}" if b > 0 else "n/a"

        steps = max(self.steps, 1)
        return (
            f"prefill DP token budget [DP{self.dp_rank}]: {self.steps} steps, "
            f"cap active {self.engaged} ({100.0 * self.engaged / steps:.0f}%), "
            f"budget mean {self.budget_sum / steps:.0f} (max {self.max_tokens}), "
            f"demand mean/max {ratio(self.demand_mean_sum, self.demand_max_sum)}, "
            f"scheduled mean/max {ratio(self.sched_mean_sum, self.sched_max_sum)} "
            f"({self.sched_mean_sum / steps:.0f}/{self.sched_max_sum / steps:.0f} "
            f"tokens per step), trimmed here {self.trimmed_here} steps, "
            f"new-request tokens est "
            f"{'n/a' if sched_ema is None else f'{sched_ema:.0f}'}"
            f"{'' if self.cap else ' (measure only)'}"
        )

    def _log(self, sched: Any) -> None:
        logger.info("%s", self.summary(getattr(sched, "_dp_new_req_tokens_ema", None)))
