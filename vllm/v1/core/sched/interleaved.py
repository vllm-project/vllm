# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import cached_property

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request


class InterleavedScheduler(AsyncScheduler):
    """Share a block-aligned budget across long prefills during decode."""

    _budget_step = -1
    _remaining: int | None = None

    @cached_property
    def _mixed_prefill_limit(self) -> int:
        # Give decodes roughly three scheduling opportunities per full chunk.
        block = self.cache_config.block_size
        return max(1, self.max_num_scheduled_tokens // (3 * block)) * block

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        limited = (
            start < request.num_prompt_tokens
            and request.num_prompt_tokens > self._mixed_prefill_limit
            and self.scheduler_config.enable_chunked_prefill
            and not request.mm_features
            and self.cache_config.block_size % self.prefill_chunk_alignment == 0
        )
        if limited:
            if self.current_step != self._budget_step:
                self._budget_step = self.current_step
                decoding = any(
                    not r.is_prefill_chunk
                    and r.num_computed_tokens >= r.num_prompt_tokens
                    and self.current_step >= r.next_decode_eligible_step
                    and not self._needs_no_more_steps(r)
                    for r in self.running
                )
                self._remaining = self._mixed_prefill_limit if decoding else None
            if self._remaining is not None:
                if not self._remaining:
                    return 0
                num_new_tokens = min(num_new_tokens, self._remaining)
        aligned = super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        if limited and self._remaining is not None:
            self._remaining -= aligned
        return aligned
