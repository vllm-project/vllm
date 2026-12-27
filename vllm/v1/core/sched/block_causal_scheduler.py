# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler of NemotronForDecision block-causal reads
(`vllm.model_executor.models.nemotron_block_causal`).

The tokens of a block attend to each other, so a block is computed in one
step: prefill chunks end on block ends. A KV page depends on the whole block
that holds it, tokens after the page included, so its prefix-cache key adds
that block's end and digest: closed blocks are shared by every prompt that
starts with the same blocks, and a hit is exact.
"""

from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger
from vllm.model_executor.models.nemotron_block_causal import (
    BlockCausalSpec,
    BlockLayout,
    request_layout,
)
from vllm.outputs import RequestError
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    generate_block_hash_extra_keys,
    hash_block_tokens,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request
from vllm.v1.token_buffer import token_slice

logger = init_logger(__name__)


def block_causal_block_hasher(
    hash_block_size: int,
    caching_hash_fn: Callable[[Any], bytes],
    layouts: dict[str, BlockLayout],
) -> Callable[[Request], list[BlockHash]]:
    """The request block hasher whose keys of prompt pages also hold the
    page's block (`BlockLayout.page_key`)."""

    def request_block_hasher(request: Request) -> list[BlockHash]:
        layout = layouts.get(request.request_id)
        prompt = request.prompt_token_ids
        assert prompt is not None
        start = len(request.block_hashes) * hash_block_size
        parent = request.block_hashes[-1] if request.block_hashes else None
        hashes: list[BlockHash] = []
        while (end := start + hash_block_size) <= request.num_tokens:
            extra_keys, _ = generate_block_hash_extra_keys(request, start, end, 0)
            if layout is not None:
                extra_keys = (*(extra_keys or ()), *layout.page_key(prompt, end))
            parent = hash_block_tokens(
                caching_hash_fn,
                parent,
                token_slice(request._all_token_ids, start, end),
                extra_keys,
            )
            hashes.append(parent)
            start = end
        return hashes

    return request_block_hasher


class BlockCausalScheduler(Scheduler):
    def __new__(cls, vllm_config, *args, **kwargs):
        # The model hook runs before the platform decides async scheduling.
        async_scheduling = vllm_config.scheduler_config.async_scheduling
        if cls is BlockCausalScheduler and async_scheduling:
            cls = BlockCausalAsyncScheduler
        return super().__new__(cls)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        spec = BlockCausalSpec.from_config(self.vllm_config.model_config.hf_config)
        assert spec is not None, "a block-causal scheduler for a bidirectional read"
        self.block_causal = spec
        self.layouts: dict[str, BlockLayout] = {}
        self._active_largest_blocks: dict[str, int] = {}
        self._step_long_prefill_threshold = 0
        self.block_hasher = None
        cache_config = self.vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            self.block_hasher = block_causal_block_hasher(
                self.hash_block_size,
                get_hash_fn_by_name(cache_config.prefix_caching_hash_algo),
                self.layouts,
            )

    def _sync_pp_microbatch_cap(self) -> None:
        if self.pp_microbatch_cap is not None:
            self.pp_microbatch_cap.min_tokens = max(
                self.scheduler_config.pp_microbatch_min_tokens,
                max(self._active_largest_blocks.values(), default=0),
            )

    def add_request(self, request: Request) -> None:
        if request.request_id in self.requests:
            # A streaming update, of a request refused below.
            super().add_request(request)
            return
        assert request.prompt_token_ids is not None
        layout = request_layout(self.block_causal, request.prompt_token_ids)
        self.layouts[request.request_id] = layout
        if self.block_hasher is not None and request._block_hasher is not None:
            request._block_hasher = self.block_hasher
            request.block_hashes.clear()
            request.update_block_hashes()
        super().add_request(request)
        budget = self.max_num_scheduled_tokens
        largest = layout.largest_block()
        error = None
        if request.resumable:
            # More input would change the blocks of computed tokens.
            error = "Block-causal reads do not take streamed inputs."
        elif largest > budget:
            error = (
                f"A block of this block-causal prompt has {largest} tokens, more "
                f"than one step computes ({budget}). Raise --max-num-batched-tokens."
            )
        if error is not None:
            self.grammar_compile_error_reqs[request.request_id] = RequestError(
                code="validation_error", message=error
            )
        elif self.pp_microbatch_cap is not None:
            self._active_largest_blocks[request.request_id] = largest
            self._sync_pp_microbatch_cap()

    def _free_request(self, request: Request, *args, **kwargs):
        self.layouts.pop(request.request_id, None)
        if self._active_largest_blocks.pop(request.request_id, None) is not None:
            self._sync_pp_microbatch_cap()
        return super()._free_request(request, *args, **kwargs)

    def _effective_long_prefill_threshold(self, num_eligible_reqs: int) -> int:
        # Apply the threshold in _clip_prefill_chunk_end so a block larger than
        # the threshold can still run whole within the remaining step budget.
        self._step_long_prefill_threshold = super()._effective_long_prefill_threshold(
            num_eligible_reqs
        )
        return 0

    def _clip_prefill_chunk_end(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        num_new_tokens = super()._clip_prefill_chunk_end(
            request, num_computed_tokens, num_new_tokens
        )
        layout = self.layouts.get(request.request_id)
        if layout is None or num_new_tokens <= 0:
            return num_new_tokens
        max_end = num_computed_tokens + num_new_tokens
        threshold = self._step_long_prefill_threshold
        if 0 < threshold < num_new_tokens and num_computed_tokens < layout.prompt_len:
            end = layout.chunk_end(num_computed_tokens, num_computed_tokens + threshold)
            if end == num_computed_tokens:
                next_end = layout.block_end(num_computed_tokens)
                if next_end <= max_end:
                    end = next_end
        else:
            end = layout.chunk_end(num_computed_tokens, max_end)
        logger.debug(
            "Block-causal prefill of %s: tokens [%d, %d) of %d.",
            request.request_id,
            num_computed_tokens,
            end,
            layout.prompt_len,
        )
        return end - num_computed_tokens


class BlockCausalAsyncScheduler(BlockCausalScheduler, AsyncScheduler): ...
