# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.v1.core.kv_cache_manager import KVCacheManager


class WaitingPrefillEstimator:
    """Estimates the tokens waiting requests have left to prefill, for
    scheduling policies that size their decisions from the prefill backlog.
    Prefix-cache lookups are memoized across steps."""

    def __init__(
        self,
        kv_cache_manager: "KVCacheManager",
        prefix_replay_tokens: int,
        block_size: int,
        connector: "KVConnectorBase_V1 | None" = None,
    ):
        self.kv_cache_manager = kv_cache_manager
        self.block_size = block_size
        self.connector = connector
        self.prefix_replay_tokens = prefix_replay_tokens
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def num_prefill_tokens(self, request: Request, *, local_only: bool = False) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not prefix-cached
        and, unless `local_only`, not known to the KV connector ahead of
        admission. SWA bounded replay recomputes the last window of a hit.
        Tokens a KV connector loads still need KV blocks, so block estimates
        pass `local_only`."""
        if request.num_computed_tokens:
            return max(0, request.num_tokens - request.num_computed_tokens)
        hit = self._num_cached_tokens(request)
        if (
            not local_only
            and self.connector is not None
            and not request.skip_reading_external_kv
        ):
            hit = self._add_connector_hit(request, hit)
        return max(0, request.num_tokens - max(0, hit - self.prefix_replay_tokens))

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

    def _add_connector_hit(self, request: Request, num_cached: int) -> int:
        """The prefix hit admission would take with the connector's hit, if
        known: admission presents the block-aligned local hit, and a remote hit
        that does not pass the local sub-block tail loads nothing."""
        assert self.connector is not None
        aligned = num_cached - num_cached % self.block_size
        num_external = self.connector.lookahead_num_new_matched_tokens(
            request, aligned, may_start_lookup=False
        )
        if not num_external:
            return num_cached
        if self.prefix_replay_tokens:
            # Admission keeps an unaligned load only if it restores the replay
            # window, which it checks with the connector at admission.
            num_external -= num_external % self.block_size
        # A full hit still computes the last token.
        return max(num_cached, min(aligned + num_external, request.num_tokens - 1))
