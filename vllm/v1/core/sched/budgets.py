# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read and set a running scheduler's budgets, for development-mode load tests.

`EngineCore.collective_rpc` serves `get_scheduler_budgets` and
`set_scheduler_budgets` with these functions when `VLLM_SERVER_DEV_MODE=1`.
The scheduler reads the attributes they set at the start of every
`schedule()`, and utility calls run on the engine thread between steps, so a
change applies from the next step.
"""

import math
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.metrics import flight_recorder

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

logger = init_logger(__name__)

_REPLY_FIRST_KEYS = {
    "warmup_slots": "reply_first_prefill_slots",
    "holdback_s": "reply_first_holdback_s",
    "warmup_tokens": "reply_first_warmup_tokens",
}


def started_max_num_scheduled_tokens(scheduler: "Scheduler") -> int:
    """The step token budget the server started with; buffers, CUDA graphs
    and the memory profile are sized for it."""
    config = scheduler.scheduler_config
    if config.max_num_scheduled_tokens is not None:
        return config.max_num_scheduled_tokens
    return config.max_num_batched_tokens


def min_max_num_scheduled_tokens(scheduler: "Scheduler") -> int:
    """The smallest step token budget every request can progress under.

    A decode needs a slot per running request. A new decode request is padded
    to `1 + num_speculative_tokens` rows or not scheduled, and drafters that
    write past the query need `num_lookahead_tokens + 1` (the margin start-up
    checks `max_num_batched_tokens` against). A prefill chunk may not end
    within `num_prefill_lookahead_tokens` of the prompt's end. Without chunked
    prefill a whole prompt must fit.
    """
    vllm_config = scheduler.vllm_config
    low = max(
        scheduler.max_num_running_reqs,
        vllm_config.num_speculative_tokens + 1,
        vllm_config.num_lookahead_tokens + 1,
        vllm_config.num_prefill_lookahead_tokens,
    )
    if not scheduler.scheduler_config.enable_chunked_prefill:
        low = max(low, scheduler.max_model_len)
    return low


def get_scheduler_budgets(scheduler: "Scheduler") -> dict[str, Any]:
    """The reply-first warm-up budget and the step token budget in force,
    with the range `set_scheduler_budgets` accepts for the latter."""
    return {
        "reply_first": scheduler.reply_first,
        "warmup_slots": scheduler.reply_first_prefill_slots,
        "holdback_s": scheduler.reply_first_holdback_s,
        "warmup_tokens": scheduler.reply_first_warmup_tokens,
        "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
        "max_num_scheduled_tokens_min": min_max_num_scheduled_tokens(scheduler),
        "max_num_scheduled_tokens_limit": started_max_num_scheduled_tokens(scheduler),
    }


def _integer(key: str, value: Any, low: int, high: int | None = None) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < low
        or (high is not None and value > high)
    ):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{key} must be an integer {bound}, got {value!r}")
    return value


def set_scheduler_budgets(scheduler: "Scheduler", **budgets: Any) -> dict[str, Any]:
    """Set any of `warmup_slots`, `holdback_s`, `warmup_tokens` (None: a
    sixteenth of the step's token budget, up to 512) and
    `max_num_scheduled_tokens` (within the range `get_scheduler_budgets`
    reports).

    Every value is checked before any applies. Returns the budgets in force
    and the steps they apply from: `applies_from_step` is the scheduler's
    step count, `applies_from_recorder_step` the flight recorder's `step`
    column (None when the recorder is off).
    """
    unknown = budgets.keys() - {*_REPLY_FIRST_KEYS, "max_num_scheduled_tokens"}
    if unknown:
        raise ValueError(f"Unknown scheduler budgets: {sorted(unknown)}")
    reply_first_keys = budgets.keys() & _REPLY_FIRST_KEYS.keys()
    if reply_first_keys and not scheduler.reply_first:
        raise ValueError(
            f"Reply-first scheduling is off; cannot set {sorted(reply_first_keys)}"
        )

    changes: dict[str, Any] = {}
    if "warmup_slots" in budgets:
        changes["reply_first_prefill_slots"] = _integer(
            "warmup_slots", budgets["warmup_slots"], 1, scheduler.max_num_active_reqs
        )
    if "holdback_s" in budgets:
        holdback_s = budgets["holdback_s"]
        if (
            not isinstance(holdback_s, int | float)
            or isinstance(holdback_s, bool)
            or not math.isfinite(holdback_s)
            or holdback_s < 0
        ):
            raise ValueError(
                f"holdback_s must be a finite number >= 0, got {holdback_s!r}"
            )
        changes["reply_first_holdback_s"] = float(holdback_s)
    if "warmup_tokens" in budgets:
        warmup_tokens = budgets["warmup_tokens"]
        changes["reply_first_warmup_tokens"] = (
            None
            if warmup_tokens is None
            else _integer("warmup_tokens", warmup_tokens, 1)
        )
    if "max_num_scheduled_tokens" in budgets:
        changes["max_num_scheduled_tokens"] = _integer(
            "max_num_scheduled_tokens",
            budgets["max_num_scheduled_tokens"],
            min_max_num_scheduled_tokens(scheduler),
            started_max_num_scheduled_tokens(scheduler),
        )

    for name, value in changes.items():
        setattr(scheduler, name, value)
    recorder = flight_recorder.get()
    current = get_scheduler_budgets(scheduler) | {
        "applies_from_step": scheduler.current_step + 1,
        "applies_from_recorder_step": (
            recorder.next_step if recorder is not None else None
        ),
    }
    logger.info("Scheduler budgets set: %s", current)
    return current
