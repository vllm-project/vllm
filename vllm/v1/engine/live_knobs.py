# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine settings that can change while it serves, for the `/trimtab` dev
routes. A value is accepted only if the engine could have booted with it, the
rest of its configuration unchanged."""

import logging
from typing import Any

from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.sched.scheduler import Scheduler

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _ceilings(scheduler: Scheduler) -> dict[str, int]:
    """The boot values, which sized the runner's buffers and CUDA graphs."""
    config = scheduler.scheduler_config
    return {
        "max_num_seqs": config.max_num_active_seqs or config.max_num_seqs,
        "max_num_batched_tokens": config.max_num_scheduled_tokens
        or config.max_num_batched_tokens,
    }


def _int_in(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"must be an integer in {low}..{high}")
    return value


def _token_budget_conflict(scheduler: Scheduler) -> str | None:
    """A limit derived from the token budget at boot that a live change would
    not reach, if any."""
    config = scheduler.scheduler_config
    if not config.enable_chunked_prefill:
        return "without chunked prefill, frontends cap prompts at the boot budget"
    if scheduler.vllm_config.speculative_config is not None:
        return "speculative decoding sizes its draft slots from the boot budget"
    if config.disable_chunked_mm_input:
        return "with disable_chunked_mm_input, a multimodal item must fit the budget"
    if scheduler.prefill_hold is not None:
        return "the prefill hold plans with the boot budget"
    return None


def _set_knob(scheduler: Scheduler, key: str, value: Any) -> int | str:
    """Apply one knob and return the value in force, or raise `ValueError`
    with the reason it is refused."""
    config = scheduler.scheduler_config
    # 1 when prefill chunks are unaligned.
    alignment = scheduler.prefill_chunk_alignment
    if key == "max_num_seqs":
        # Admission only: running requests finish, and the model runner keeps
        # its max_num_seqs slots.
        scheduler.max_num_active_reqs = _int_in(
            value, 1, _ceilings(scheduler)["max_num_seqs"]
        )
    elif key == "max_num_batched_tokens":
        if reason := _token_budget_conflict(scheduler):
            raise ValueError(reason)
        # As at boot: a decode token per runner slot, beside an aligned chunk.
        floor = scheduler.max_num_running_reqs + (alignment if alignment > 1 else 0)
        scheduler.max_num_scheduled_tokens = _int_in(
            value, floor, _ceilings(scheduler)["max_num_batched_tokens"]
        )
    elif key == "long_prefill_token_threshold":
        _int_in(value, 0, scheduler.max_model_len)
        if value and not config.enable_chunked_prefill:
            raise ValueError("needs chunked prefill")
        if alignment > 1 and 0 < value <= alignment:
            raise ValueError(f"must be 0 or above the chunk alignment ({alignment})")
        config.long_prefill_token_threshold = value
    elif key == "log_level":
        value = str(value).upper()
        if value not in LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(LOG_LEVELS)}")
        # This process only: the frontend and workers keep their level.
        logging.getLogger("vllm").setLevel(value)
    else:
        raise ValueError("unknown knob")
    return value


def set_knobs(scheduler: SchedulerInterface, knobs: dict[str, Any]) -> dict[str, Any]:
    """Apply each knob that is valid and report the rest with a reason."""
    assert isinstance(scheduler, Scheduler)
    applied: dict[str, int | str] = {}
    rejected: dict[str, str] = {}
    for key, value in knobs.items():
        try:
            applied[key] = _set_knob(scheduler, key, value)
        except ValueError as e:
            rejected[key] = str(e)
    return {"ok": not rejected, "applied": applied, "rejected": rejected}


def get_knobs(scheduler: SchedulerInterface) -> dict[str, Any]:
    """The values in force. `running` can exceed `max_num_seqs` until requests
    admitted under a higher limit finish."""
    assert isinstance(scheduler, Scheduler)
    return {
        "max_num_seqs": scheduler.max_num_active_reqs,
        "max_num_batched_tokens": scheduler.max_num_scheduled_tokens,
        "long_prefill_token_threshold": (
            scheduler.scheduler_config.long_prefill_token_threshold
        ),
        "log_level": logging.getLevelName(
            logging.getLogger("vllm").getEffectiveLevel()
        ),
        "running": len(scheduler.running),
        "ceilings": _ceilings(scheduler),
    }
