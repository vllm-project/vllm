# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Executors for native KV hint actions on the GPU (G1) tier."""

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_hints.actions import Invalidate
from vllm.v1.kv_hints.dispatch import KvHintResult
from vllm.v1.kv_hints.fields import BlockHashes, Location, OutputTokens, TokenRange

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request


class G1InvalidateExecutor:
    """Runs `vllm.invalidate` on the GPU prefix cache.

    Eviction removes the hash of each block and emits `BlockRemoved`. A freed
    block without a hash goes to the front of the free queue, so invalidated
    blocks are reused first.
    """

    locations: frozenset[Location] = frozenset({"GPU"})

    def __init__(self, kv_cache_manager: "KVCacheManager") -> None:
        self.kv_cache_manager = kv_cache_manager

    def apply(
        self, hints: Sequence[Invalidate], request: "Request | None"
    ) -> list[KvHintResult]:
        if request is None:
            return [KvHintResult("unsupported", reason="No carrying request")] * len(
                hints
            )
        results = []
        block_ids: set[int] = set()
        for hint in hints:
            if isinstance(hint.blocks, BlockHashes):
                results.append(
                    KvHintResult(
                        "unsupported",
                        reason="block_hashes need a lookup by 64-bit hash, "
                        "which is a follow-up",
                    )
                )
                continue
            if self.kv_cache_manager.enable_caching:
                block_ids.update(self._block_ids(hint.blocks, request))
            results.append(KvHintResult("applied"))
        if block_ids:
            self.kv_cache_manager.evict_blocks(block_ids)
        return results

    def _block_ids(
        self, blocks: TokenRange | OutputTokens, request: "Request"
    ) -> Iterator[int]:
        """IDs of every block that holds a token of the range."""
        if isinstance(blocks, OutputTokens):
            start, end = request.num_prompt_tokens, request.num_tokens
        else:
            start = blocks.start
            end = request.num_tokens if blocks.end is None else blocks.end
        manager = self.kv_cache_manager
        for group, ids in zip(
            manager.coordinator.single_type_managers,
            manager.get_block_ids(request.request_id),
        ):
            # Mamba blocks hold state, not tokens at fixed positions. A group
            # with its own pool is a host tier, not the GPU.
            if isinstance(group, MambaManager) or group.block_pool is not (
                manager.block_pool
            ):
                continue
            yield from ids[start // group.block_size : cdiv(end, group.block_size)]
