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
        connector: "KVConnectorBase_V1 | None",
    ):
        self.kv_cache_manager = kv_cache_manager
        self.prefix_replay_tokens = prefix_replay_tokens
        self.block_size = block_size
        self.connector = connector
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def num_prefill_tokens(self, request: Request, *, local_only: bool = False) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not prefix-cached
        and not known to the KV connector. SWA bounded replay recomputes the
        last window of a hit. Tokens that a connector will load still need KV
        blocks: `local_only` leaves them in, to size those."""
        done = request.num_computed_tokens
        if not done:
            hit = self._num_cached_tokens(request)
            if not local_only:
                hit = max(hit, self._num_connector_tokens(request, hit))
            done = max(0, hit - self.prefix_replay_tokens)
        return max(0, request.num_tokens - done)

    def _num_connector_tokens(self, request: Request, num_cached: int) -> int:
        """End of the prefix that admission would load, as far as the KV
        connector knows it already, or 0. Admission asks with the local hit cut
        to whole blocks and always computes the last token."""
        if self.connector is None or request.skip_reading_external_kv:
            return 0
        local = num_cached - num_cached % self.block_size
        external = self.connector.lookahead_num_new_matched_tokens(
            request, local, may_start_lookup=False
        )
        if not external:
            return 0
        if self.prefix_replay_tokens:
            # A load is cut to whole blocks too, unless it brings the window.
            external -= external % self.block_size
        return min(local + external, request.num_tokens - 1)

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
