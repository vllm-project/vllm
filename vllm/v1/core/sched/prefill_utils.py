# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


@dataclass(slots=True)
class _PrefixHit:
    """What is known of a waiting request's prefix hit while its `num_tokens`
    stays the same."""

    num_tokens: int
    num_cached: int = -1
    """Local prefix-cache hit, -1 until probed."""
    prefix: int = 0
    """Cached prefix probed with `num_cached`, to tell when it grows."""
    invalidations: int = 0
    """The block pool's `prefix_cache_invalidation_count` when probed."""
    lookup_hit: int | None = None
    """Local and external hit of the scheduler's last lookup."""


class WaitingPrefillEstimator:
    """Estimates the tokens waiting requests have left to prefill, for
    scheduling policies that size their decisions from the prefill backlog.
    Prefix-cache lookups are memoized across steps.

    A KV connector's hit is known only from the scheduler's lookup, which it
    reports with `record_lookup`; the estimator never queries the connector."""

    def __init__(
        self,
        kv_cache_manager: "KVCacheManager",
        prefix_replay_tokens: int,
        has_kv_connector: bool,
    ):
        self.kv_cache_manager = kv_cache_manager
        self.prefix_replay_tokens = prefix_replay_tokens
        self.has_kv_connector = has_kv_connector
        self._hits = weakref.WeakKeyDictionary[Request, _PrefixHit]()

    def num_prefill_tokens(self, request: Request) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not hit by the
        local prefix cache, nor by the KV connector at the last lookup.
        SWA bounded replay recomputes the last window of a prefix-cache hit."""
        if request.num_computed_tokens:
            return max(0, request.num_tokens - request.num_computed_tokens)
        local_hit = max(0, self._num_cached_tokens(request) - self.prefix_replay_tokens)
        remaining = max(0, request.num_tokens - local_hit)
        lookup_hit = self._lookup_hit(request)
        if lookup_hit is not None:
            # A full hit still computes the last token.
            remaining = min(remaining, max(1, request.num_tokens - lookup_hit))
        return remaining

    def awaits_lookup(self, request: Request) -> bool:
        """Whether a KV connector may hit more of the request than
        `num_prefill_tokens` counts, with no lookup yet to tell how much."""
        return (
            self.has_kv_connector
            and not request.num_computed_tokens
            and not request.skip_reading_external_kv
            and self._lookup_hit(request) is None
        )

    def num_cached_tokens(self, request: Request) -> int:
        """Tokens of the request's prompt in the local prefix cache."""
        return self._num_cached_tokens(request)

    def record_lookup(self, request: Request, num_hit_tokens: int) -> None:
        """The scheduler looked up the prefix hit of a waiting request: the
        local prefix cache and the KV connector together save it computing
        `num_hit_tokens`."""
        if self.has_kv_connector:
            self._hit(request).lookup_hit = num_hit_tokens

    def _hit(self, request: Request) -> _PrefixHit:
        """The request's entry, emptied when its `num_tokens` changed
        (preemption, streaming input)."""
        hit = self._hits.get(request)
        if hit is None or hit.num_tokens != request.num_tokens:
            hit = self._hits[request] = _PrefixHit(request.num_tokens)
        return hit

    def _lookup_hit(self, request: Request) -> int | None:
        hit = self._hits.get(request)
        if hit is None or hit.num_tokens != request.num_tokens:
            return None
        return hit.lookup_hit

    def _num_cached_tokens(self, request: Request) -> int:
        """`get_num_cached_tokens`, redone only when num_tokens changes, more
        of the request's prefix has been cached since, or some of it has been
        evicted or reset since.

        The growth probe starts after the probed prefix and cannot see a loss
        within it. Once the prefix cache has lost blocks (the block pool counts
        such invalidations), the probe starts one block earlier instead: blocks
        are freed and so evicted tail first, so a cached prefix loses its last
        block before any earlier one, and a reset drops them all."""
        kv_cache_manager = self.kv_cache_manager
        block_pool = kv_cache_manager.block_pool
        hit = self._hit(request)
        invalidations = block_pool.prefix_cache_invalidation_count
        probe_from = hit.prefix
        if hit.invalidations != invalidations:
            probe_from = max(0, hit.prefix - block_pool.hash_block_size)
        if (
            hit.num_cached >= 0
            and kv_cache_manager.extend_cached_prefix(request, probe_from) == hit.prefix
        ):
            hit.invalidations = invalidations
            return hit.num_cached
        hit.num_cached = kv_cache_manager.get_num_cached_tokens(request)
        hit.prefix = kv_cache_manager.extend_cached_prefix(request, hit.num_cached)
        hit.invalidations = invalidations
        return hit.num_cached
