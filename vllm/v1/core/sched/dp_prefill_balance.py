# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP prefill lockstep balancing (SchedulerConfig.dp_prefill_balance).

The DP ranks of an expert-parallel group wait for each other in every MoE
layer, so a lockstep step costs its busiest rank's work. With balancing on, the
DP engine core (DPEngineCoreProc) runs one small CPU all-reduce per step over
the engine DP group and the scheduler uses it in three cumulative levels:

- ``pullup``: a rank lighter than the step's busiest rank lets its running
  prompt chunks that ``long_prefill_token_threshold`` cut take up to the
  difference (Scheduler._dp_prefill_pull_up).
- ``step_cap``: the token budget of the next steps is the group's outstanding
  prompt tokens per rank (``dp_step_token_cap``), so a lightly loaded group
  runs short steps instead of one rank's full-budget chunk holding every rank.
- ``time_cap``: the next steps' cost budget (the ``prefill_context_cost_c0``
  chunk cost) is the cost of the step token cap at the group's
  demand-weighted mean context (``time_cap_cost_budget``), so ranks on long
  contexts take fewer tokens.

This module holds the exchanged records and the policies both sides share.
"""

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

DPPrefillBalanceMode = Literal["off", "pullup", "step_cap", "time_cap"]

# DP lockstep step cap: floor when the model has no CUDA-graph capture sizes,
# and the granularity the cap is rounded up to.
DP_STEP_TOKEN_FLOOR = 2048
DP_STEP_TOKEN_ALIGN = 128
# Time cap: the cost budget never drops below the cost of this many tokens
# (or the step budget, if smaller) at context 0.
TIME_CAP_FLOOR_TOKENS = 2048


class DPPrefillReport(NamedTuple):
    """One DP rank's part of the per-step exchange."""

    num_tokens: int
    """Tokens this rank scheduled in the step so far."""
    demand: int
    """Prompt tokens this rank can still compute after the step."""
    demand_tokens: int = 0
    """Time cap only: outstanding prompt tokens, clamped at one step budget."""
    demand_ctx_tokens: int = 0
    """Time cap only: the same tokens, each weighted by its context length."""


# Called by the scheduler exactly once in a schedule() armed with it; returns
# the largest ``num_tokens`` over the DP ranks.
DPPrefillExchange = Callable[[DPPrefillReport], int]


class DPPrefillBalance(NamedTuple):
    """What every DP rank applies to its next steps after an exchange (the
    same on every rank)."""

    step_token_cap: int | None
    """Token budget of the next steps; None = the configured budget."""
    demand_tokens: int
    """Group sum of DPPrefillReport.demand_tokens."""
    demand_ctx_tokens: int
    """Group sum of DPPrefillReport.demand_ctx_tokens."""


def uses_step_cap(mode: str) -> bool:
    return mode in ("step_cap", "time_cap")


def dp_step_token_cap(
    total_demand: int, dp_size: int, max_tokens: int, floor: int
) -> int | None:
    """Token budget of a DP rank's next lockstep steps (None = uncapped).

    The steps of an EP group's DP ranks run in lockstep and cost the busiest
    rank's chunk, while a request's admission and each of its chunks wait for
    whole steps. The cap is the group's outstanding prompt tokens per rank
    (rounded up), so the group finishes that work in short steps instead of
    one rank's full-budget chunk holding every rank; at saturation it reaches
    the configured budget (no cap). It never goes below ``floor`` (the largest
    CUDA-graph batch), where shorter steps stop paying off.
    """
    floor = min(floor, max_tokens)
    mean = -(-total_demand // max(dp_size, 1))
    cap = -(-mean // DP_STEP_TOKEN_ALIGN) * DP_STEP_TOKEN_ALIGN
    if cap >= max_tokens:
        return None
    return max(cap, floor)


def time_cap_cost_budget(
    cap_tokens: int | None,
    max_tokens: int,
    demand_tokens: int,
    demand_ctx_tokens: int,
    c0: int,
) -> float:
    """Cost budget T* of the next steps under the time cap: the cost of the
    step token cap (or the full budget) at the group's demand-weighted mean
    context, floored at the cost of TIME_CAP_FLOOR_TOKENS tokens at context 0."""
    budget = cap_tokens or max_tokens
    ref = demand_ctx_tokens / demand_tokens if demand_tokens > 0 else 0.0
    tstar = budget * (1.0 + (ref + 0.5 * budget) / c0)
    floor = min(TIME_CAP_FLOOR_TOKENS, budget)
    return max(tstar, floor * (1.0 + 0.5 * floor / c0))


def pack_dp_prefill_report(
    report: DPPrefillReport, rank: int, size: int, max_tokens: int
) -> list[int]:
    """This rank's vector for the exchange's SUM all-reduce: the scheduled
    token count in its own slot of ``size``, then the summed slots: demand
    (clamped at one step budget: a long cold prompt counts as one full step,
    not all of its tokens), 1 (counts the ranks taking part), and the time
    cap's demand tokens and tokens x context."""
    counts = [0] * (size + 4)
    counts[rank] = report.num_tokens
    counts[size] = min(report.demand, max_tokens)
    counts[size + 1] = 1
    counts[size + 2] = report.demand_tokens
    counts[size + 3] = report.demand_ctx_tokens
    return counts


def unpack_dp_prefill_counts(
    counts: Sequence[int], size: int, mode: str, max_tokens: int, floor: int
) -> tuple[int, DPPrefillBalance | None]:
    """The all-reduced vector -> (largest token count of any DP rank, what the
    next steps apply; None with ``mode`` "pullup")."""
    if counts[size + 1] != size:
        # A collective paired with a different one on some rank shows up here
        # instead of returning a wrong count.
        raise RuntimeError(
            "DP prefill exchange is out of step across DP ranks "
            f"({counts[size + 1]} of {size} ranks)."
        )
    busiest = max(counts[:size])
    if not uses_step_cap(mode):
        return busiest, None
    return busiest, DPPrefillBalance(
        dp_step_token_cap(counts[size], size, max_tokens, floor),
        counts[size + 2],
        counts[size + 3],
    )
