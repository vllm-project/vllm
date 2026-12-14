# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunk-clock paged KV cache managers for dynamic-chunking models.

Dynamic-chunking models advance their global Transformer KV cache only when a
chunk boundary is committed rather than on every byte token. `ChunkClockKVManager`
and `ChunkClockSlidingWindowManager` size physical `BlockPool` allocations using
exact committed chunk counts plus in-flight upper bounds tracked by
`ChunkBoundTracker`, trimming excess prefill reservations once each slice settles.
"""

import weakref
from collections.abc import Sequence
from typing import Any, ClassVar

from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.attention.attention import Attention
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, ManagerConfig
from vllm.v1.request import Request


class ChunkBoundTracker:
    """Tracks committed global chunks and in-flight upper bounds per request."""

    def __init__(self) -> None:
        self.committed: dict[str, int] = {}
        self.reserved_upper: dict[str, int] = {}
        self.pending_overwrites: set[str] = set()

    def required_slots(self, request_id: str, fallback_byte_tokens: int) -> int:
        """Return the safe upper-bound number of global chunk KV slots needed."""
        bound = self.reserved_upper.get(request_id)
        if bound is not None:
            return max(1, bound)
        return max(1, fallback_byte_tokens)

    def on_schedule_prefill(self, request_id: str, slice_bytes: int) -> int:
        """Reserve worst-case `slice_bytes` chunk headroom for a prefill slice."""
        base = self.committed.get(request_id, 0)
        upper = max(
            self.reserved_upper.get(request_id, base),
            base + max(1, int(slice_bytes)),
        )
        self.reserved_upper[request_id] = upper
        return upper

    def on_schedule_decode(self, request_id: str, in_flight_steps: int = 1) -> int:
        """Reserve at most one chunk per in-flight decode macro-step."""
        base = self.committed.get(request_id, 0)
        upper = max(
            base + max(1, int(in_flight_steps)),
            self.reserved_upper.get(request_id, 0),
        )
        self.reserved_upper[request_id] = upper
        return upper

    def on_step_settled(
        self, request_id: str, committed_chunks: int, in_flight_steps: int
    ) -> int:
        """Reconcile exact committed chunk count reported by the GPU worker."""
        exact = max(0, int(committed_chunks))
        self.committed[request_id] = exact
        tight = exact + max(0, int(in_flight_steps))
        self.reserved_upper[request_id] = max(1, tight)
        return self.reserved_upper[request_id]

    def remove_request(self, request_id: str) -> None:
        """Drop tracking metadata for a finished or evicted request."""
        self.committed.pop(request_id, None)
        self.reserved_upper.pop(request_id, None)
        self.pending_overwrites.discard(request_id)


_TRACKERS_BY_CACHE_ID: dict[int, ChunkBoundTracker] = {}
_DEFAULT_TRACKER = ChunkBoundTracker()


def get_chunk_tracker(cache_config: CacheConfig | None) -> ChunkBoundTracker:
    """Return the `ChunkBoundTracker` associated with `cache_config`."""
    if cache_config is None:
        return _DEFAULT_TRACKER
    cid = id(cache_config)
    tracker = _TRACKERS_BY_CACHE_ID.get(cid)
    if tracker is None:
        tracker = ChunkBoundTracker()
        _TRACKERS_BY_CACHE_ID[cid] = tracker
        weakref.finalize(cache_config, _TRACKERS_BY_CACHE_ID.pop, cid, None)
    return tracker


class _ChunkClockManagerMixin:
    """Shared chunk-bound sizing and excess-block trimming for chunk-clock KV."""

    uses_slot_mapping: ClassVar[bool] = False
    supports_fine_grained_hash_lookup: ClassVar[bool] = False
    zeroes_new_blocks: ClassVar[bool] = False

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs: Any) -> None:
        super().__init__(kv_cache_group, **kwargs)  # type: ignore[misc]
        self.tracker: ChunkBoundTracker = _DEFAULT_TRACKER

    def bind_tracker(self, tracker: ChunkBoundTracker) -> None:
        """Attach the engine instance's `ChunkBoundTracker`."""
        self.tracker = tracker

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        del config
        return False

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        block_size: int,
        manager_config: ManagerConfig,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        del (
            block_hashes,
            max_length,
            block_pool,
            block_size,
            manager_config,
            alignment_tokens,
            dcp_world_size,
            num_request_tokens,
        )
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int] = (),
    ) -> None:
        del request, num_tokens, retention_interval, replay_boundaries
        return None

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        chunk_slots = self.tracker.required_slots(request_id, num_tokens)
        committed = self.tracker.committed.get(request_id, 0)
        return super().get_num_blocks_to_allocate(  # type: ignore[misc]
            request_id=request_id,
            num_tokens=chunk_slots,
            new_computed_blocks=new_computed_blocks,
            total_computed_tokens=min(total_computed_tokens, committed),
            num_local_computed_tokens=min(num_local_computed_tokens, committed),
            num_tokens_main_model=min(num_tokens_main_model, chunk_slots),
            apply_admission_cap=apply_admission_cap,
            prefill_end=min(prefill_end, chunk_slots) if prefill_end else 0,
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        chunk_slots = self.tracker.required_slots(request_id, num_tokens)
        return super().allocate_new_blocks(  # type: ignore[misc]
            request_id=request_id,
            num_tokens=chunk_slots,
            num_tokens_main_model=min(num_tokens_main_model, chunk_slots),
        )

    def trim_to_chunks(
        self, request_id: str, required_chunk_slots: int
    ) -> list[int] | None:
        """Free tail blocks above `cdiv(required_chunk_slots, block_size)`."""
        req_blocks = self.req_to_blocks.get(request_id)  # type: ignore[attr-defined]
        if not req_blocks:
            return None
        keep_blocks = max(
            1,
            cdiv(max(1, int(required_chunk_slots)), self.block_size),  # type: ignore[attr-defined]
        )
        if len(req_blocks) <= keep_blocks:
            return None
        excess = [b for b in req_blocks[keep_blocks:] if not b.is_null]
        del req_blocks[keep_blocks:]
        if excess:
            self.block_pool.free_blocks(excess)  # type: ignore[attr-defined]
        if request_id in self.num_cached_block:  # type: ignore[attr-defined]
            self.num_cached_block[request_id] = min(  # type: ignore[attr-defined]
                self.num_cached_block[request_id],
                keep_blocks,  # type: ignore[attr-defined]
            )
        return [blk.block_id for blk in req_blocks]


class ChunkClockKVManager(_ChunkClockManagerMixin, FullAttentionManager):
    """Allocates full-attention physical KV blocks per committed global chunk."""


class ChunkClockSlidingWindowManager(_ChunkClockManagerMixin, SlidingWindowManager):
    """Allocates sliding-window KV blocks per chunk and recycles expired blocks."""

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        del processed_computed_tokens, num_prompt_tokens
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return
        committed_chunks = self.tracker.committed.get(request_id, 0)
        num_skipped_tokens = self.get_num_skipped_tokens(committed_chunks)
        if num_skipped_tokens <= 0:
            return
        num_skipped_blocks = min(num_skipped_tokens // self.block_size, len(blocks))
        if any(not b.is_null for b in blocks[:num_skipped_blocks]):
            super().remove_skipped_blocks(
                request_id, committed_chunks, num_prompt_tokens=None
            )
            self.tracker.pending_overwrites.add(request_id)


class ChunkClockAttention(Attention):
    """Attention layer opting into chunk-clock full or sliding-window KV."""

    def __init__(self, *args: Any, chunk_clock_kv: bool = True, **kwargs: Any) -> None:
        self.use_chunk_clock_kv = bool(chunk_clock_kv)
        super().__init__(*args, **kwargs)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        base_cfg = super().get_kv_cache_config(vllm_config)
        if not self.use_chunk_clock_kv:
            return base_cfg
        if isinstance(base_cfg.manager_config.params, SlidingWindowManager.Params):
            return ChunkClockSlidingWindowManager.layer_config(
                base_cfg.spec,
                sliding_window=base_cfg.manager_config.params.sliding_window,
            )
        return ChunkClockKVManager.layer_config(base_cfg.spec)
