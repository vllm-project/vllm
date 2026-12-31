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
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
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

    def _num_cached_tokens(self, request: Request) -> int:
        """`get_num_cached_tokens`, redone only when num_tokens changes
        (preemption), more of the request's prefix has been cached since, or
        the counted prefix has been evicted."""
        kv_cache_manager = self.kv_cache_manager
        if kv_cache_manager.num_kv_cache_groups > 1:
            # Hybrid models: the effective hit is reconciled across attention
            # groups, and sliding-window blocks or Mamba states can be evicted
            # while the full-attention blocks stay cached. Re-query all groups
            # on every pass instead of memoizing a hit that only the
            # full-attention probe below would revalidate.
            return kv_cache_manager.get_num_cached_tokens(request)
        cached = self._cached_tokens.get(request)
        if cached is not None and cached[0] == request.num_tokens:
            _, num_cached, prefix = cached
            if (
                self._prefix_still_cached(request, prefix)
                and kv_cache_manager.extend_cached_prefix(request, prefix) == prefix
            ):
                return num_cached
        num_cached = kv_cache_manager.get_num_cached_tokens(request)
        prefix = kv_cache_manager.extend_cached_prefix(request, num_cached)
        self._cached_tokens[request] = (request.num_tokens, num_cached, prefix)
        return num_cached

    def _prefix_still_cached(self, request: Request, prefix: int) -> bool:
        """Whether the last block counted in `prefix` is still cached.

        `extend_cached_prefix` only probes blocks after `prefix`, so on its own
        it cannot see blocks of the counted prefix being evicted while the
        request waits. The last block's hash is checked instead; a missing
        block implies every later block misses too.
        """
        if prefix <= 0:
            return True
        kv_cache_manager = self.kv_cache_manager
        block_size = kv_cache_manager.block_pool.hash_block_size
        last_block = prefix // block_size - 1
        block_hashes = request.block_hashes
        if last_block >= len(block_hashes):
            return False
        group_ids = kv_cache_manager.prefix_probe_group_ids
        if not group_ids:
            # No full-attention probe groups: nothing cheap to probe per block.
            return False
        block_hash = block_hashes[last_block]
        return (
            kv_cache_manager.block_pool.get_cached_block(block_hash, group_ids)
            is not None
        )
