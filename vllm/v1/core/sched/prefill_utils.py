# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


class WaitingPrefillEstimator:
    """Estimates the tokens waiting requests have left to prefill, for
    scheduling policies that size their decisions from the prefill backlog.
    Prefix-cache lookups are memoized across steps."""

    def __init__(self, kv_cache_manager: "KVCacheManager", prefix_replay_tokens: int):
        self.kv_cache_manager = kv_cache_manager
        self.prefix_replay_tokens = prefix_replay_tokens
        # (num_tokens, prefix-cache hit, probe result) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def num_prefill_tokens(self, request: Request) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not prefix-cached.
        SWA bounded replay recomputes the last window of a prefix-cache hit."""
        done = request.num_computed_tokens or max(
            0, self._num_cached_tokens(request) - self.prefix_replay_tokens
        )
        return max(0, request.num_tokens - done)

    def _probe(self, request: Request, previous: int) -> int:
        manager = self.kv_cache_manager
        if manager.prefix_probe_group_ids:
            return manager.extend_cached_prefix(request, previous)
        # Without a full-attention group there is no prefix boundary to probe.
        return manager.block_pool.cached_block_hash_to_block.revision

    def _num_cached_tokens(self, request: Request) -> int:
        cached = self._cached_tokens.get(request)
        if cached is not None and cached[0] == request.num_tokens:
            _, num_cached, probe = cached
            if self._probe(request, probe) == probe:
                return num_cached
        num_cached = self.kv_cache_manager.get_num_cached_tokens(request)
        self._cached_tokens[request] = (
            request.num_tokens,
            num_cached,
            self._probe(request, num_cached),
        )
        return num_cached
