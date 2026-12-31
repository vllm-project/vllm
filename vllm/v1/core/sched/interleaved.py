# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import cached_property
from weakref import ReferenceType, WeakKeyDictionary, ref

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request


class InterleavedScheduler(AsyncScheduler):
    """Share a block-aligned budget across long text prefills during decode."""

    _budget_step = -1
    _remaining: int | None = None
    _turn: ReferenceType[Request] | None = None

    @cached_property
    def _blocked(self) -> WeakKeyDictionary[Request, None]:
        return WeakKeyDictionary()

    @cached_property
    def _mixed_prefill_limit(self) -> int:
        block = self.cache_config.block_size
        # Leave room for a legal split even just beyond an aligned boundary.
        minimum = self.prefill_chunk_alignment + max(1, self.num_prefill_lookahead)
        blocks = max(self.max_num_scheduled_tokens // (3 * block), cdiv(minimum, block))
        return blocks * block

    def _refresh_budget(self) -> None:
        decoding = any(
            not r.is_prefill_chunk
            and r.num_computed_tokens >= r.num_prompt_tokens
            and self.current_step >= r.next_decode_eligible_step
            and not self._needs_no_more_steps(r)
            for r in self.running
        )
        if not decoding or self.current_step != self._budget_step + 1:
            self._blocked.clear()
        self._budget_step = self.current_step
        self._remaining = self._mixed_prefill_limit if decoding else None
        self._turn = None
        while self._blocked:
            oldest = next(iter(self._blocked))
            del self._blocked[oldest]
            if self.requests.get(oldest.request_id) is oldest:
                self._turn = ref(oldest)
                break

    def _clip_prefill_chunk_end(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        if (
            not num_new_tokens
            or request.num_tokens - num_computed_tokens <= 1
            or request.num_tokens <= self._mixed_prefill_limit
            or request.mm_features
            or not self.scheduler_config.enable_chunked_prefill
        ):
            return super()._clip_prefill_chunk_end(
                request, num_computed_tokens, num_new_tokens
            )

        if self._budget_step != self.current_step:
            self._refresh_budget()
        if self._remaining is not None:
            limit = self._remaining
            # Reserve one block within the shared budget for the oldest waiter.
            if self._turn is not None:
                if self._turn() is request:
                    self._turn = None
                else:
                    limit = max(0, limit - self.cache_config.block_size)
            if num_new_tokens > limit:
                num_new_tokens = limit
                if limit and self.need_mamba_block_aligned_split:
                    num_new_tokens = super()._mamba_block_aligned_split(
                        request,
                        limit,
                        num_computed_tokens - request.num_computed_tokens,
                    )

        tokens = super()._clip_prefill_chunk_end(
            request, num_computed_tokens, num_new_tokens
        )
        if self._remaining is not None:
            if tokens:
                self._remaining -= tokens
                self._blocked.pop(request, None)
            else:
                self._blocked[request] = None
        return tokens
