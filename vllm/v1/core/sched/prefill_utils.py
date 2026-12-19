# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


def find_waiting_prefix(
    request: Request,
    waiting: Iterable[Request],
    block_size: int,
    hash_block_size: int,
    prefill_chunk_alignment: int,
) -> int:
    """Find a whole-page fork not yet passed by this chunked prefill."""
    first = request.num_computed_tokens // block_size + 1
    stride = block_size // hash_block_size
    hashes = request.block_hashes
    last = min(len(hashes) // stride, (request.num_prompt_tokens - 1) // block_size)
    if first >= last:
        return 0

    # Aligned prefill cannot leave just one uncached token at admission.
    min_tail = 2 if prefill_chunk_alignment > 1 else 1
    for peer in waiting:
        if (
            peer.status != RequestStatus.WAITING
            or peer.num_computed_tokens
            or peer.prefix_cache_hit_limit is not None
        ):
            continue
        other = peer.block_hashes
        end = (peer.num_prompt_tokens - min_tail) // block_size
        hi = min(last, len(other) // stride, end)
        if hi < first or hashes[first * stride - 1] != other[first * stride - 1]:
            continue
        # Hashes include all preceding blocks, including the cache salt.
        lo = first
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if hashes[mid * stride - 1] == other[mid * stride - 1]:
                lo = mid
            else:
                hi = mid - 1
        if lo < last:  # The prompt's own last checkpoint is already retained.
            return lo * block_size
    return 0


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
        (preemption) or more of the request's prefix has been cached since."""
        kv_cache_manager = self.kv_cache_manager
        cached = self._cached_tokens.get(request)
        if cached is not None and cached[0] == request.num_tokens:
            _, num_cached, prefix = cached
            if kv_cache_manager.extend_cached_prefix(request, prefix) == prefix:
                return num_cached
        num_cached = kv_cache_manager.get_num_cached_tokens(request)
        prefix = kv_cache_manager.extend_cached_prefix(request, num_cached)
        self._cached_tokens[request] = (request.num_tokens, num_cached, prefix)
        return num_cached
