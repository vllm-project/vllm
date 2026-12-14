# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler


class PPMicrobatchCap:
    """Caps each PP step's token budget at the uncached prefill backlog /
    pp_size (at least `min_tokens`) plus running decode tokens, so a light
    prefill load is split into chunks that fill every pipeline stage."""

    def __init__(self, scheduler: "Scheduler", pp_size: int, min_tokens: int):
        self.scheduler = scheduler
        self.pp_size = pp_size
        self.min_tokens = min_tokens

    @classmethod
    def create(cls, scheduler: "Scheduler", pp_size: int) -> "PPMicrobatchCap | None":
        """None without PP, when disabled, or when prefills can't be freely
        chunked."""
        config = scheduler.scheduler_config
        if (
            pp_size == 1
            or not config.pp_microbatch_min_tokens
            or not config.enable_chunked_prefill
            or config.disable_chunked_mm_input
            or scheduler.need_mamba_block_aligned_split
            or scheduler.prefill_chunk_alignment > 1
        ):
            return None
        return cls(scheduler, pp_size, config.pp_microbatch_min_tokens)

    def apply(self, budget: int) -> int:
        scheduler = self.scheduler
        waiting_queues = (
            scheduler.kv_holding_waiting,
            scheduler.waiting,
            scheduler.async_kv_waiting,
        )
        # Parked async KV loads are counted with the waiting requests.
        prefill = sum(
            max(0, request.num_tokens - request.num_computed_tokens)
            for request in scheduler._inflight_prefills
            if request.status == RequestStatus.RUNNING
        )
        if not prefill and not any(waiting_queues):
            return budget  # No prefill to split.
        decode = sum(
            1 + len(request.spec_token_ids)
            for request in scheduler.running
            if request.num_computed_tokens >= request.num_prompt_tokens
            and not scheduler._needs_no_more_steps(request)
        )
        num_prefill_tokens = scheduler.prefill_estimator.num_prefill_tokens
        for request in itertools.chain(*waiting_queues):
            if prefill >= budget * self.pp_size:
                break  # cap already at the full budget
            prefill += num_prefill_tokens(request)
        # num_prefill_lookahead: the MTP lookahead reservation must leave a token.
        # spec_pad_floor: pad_spec_decode pads a 1-token waiting chunk (e.g. a
        # full prefix-cache hit) to 1 + num_spec_tokens and breaks if it does
        # not fit in the token budget.
        spec_pad_floor = (
            1 + scheduler.num_spec_tokens if scheduler.can_pad_spec_decode else 0
        )
        cap = max(
            self.min_tokens,
            scheduler.num_prefill_lookahead,
            spec_pad_floor,
            cdiv(prefill, self.pp_size),
        )
        return min(budget, cap + decode)
