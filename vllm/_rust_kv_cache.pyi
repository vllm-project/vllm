# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Type stubs for the native `vllm._rust_kv_cache` PyO3 extension."""

from collections.abc import Sequence
from typing import Literal, Protocol, TypeAlias

ComputedBlocks: TypeAlias = NativeBlockView | Sequence[Sequence[int]]
RawKVCacheEvent: TypeAlias = (
    tuple[Literal[0], int, int, int, int, list[int]]
    | tuple[Literal[1], int, int]
    | tuple[Literal[2], int, bytes]
    | tuple[Literal[3]]
)

class KVCacheRequest(Protocol):
    """Request attributes read across the boundary by `PyRequestReader`."""

    @property
    def request_id(self) -> str: ...
    @property
    def num_computed_tokens(self) -> int: ...
    @property
    def num_prompt_tokens(self) -> int: ...
    @property
    def num_in_flight_tokens(self) -> int: ...
    @property
    def num_tokens(self) -> int: ...
    @property
    def block_hashes(self) -> Sequence[bytes]: ...
    @property
    def shared_prefix_boundary(self) -> int: ...

class NativeBlockView:
    def is_empty(self) -> bool: ...
    def num_groups(self) -> int: ...
    def to_packed_bytes(self) -> tuple[bytes, list[int]]: ...
    def to_lists(self) -> list[list[int]]: ...

class ManagerConfig:
    @staticmethod
    def full_attention(
        block_size: int, *, max_admission_blocks: int = 0
    ) -> ManagerConfig: ...
    @staticmethod
    def rswa(
        block_size: int, rswa_window: int, *, max_admission_blocks: int = 0
    ) -> ManagerConfig: ...
    @staticmethod
    def sliding_window(
        block_size: int,
        window_size: int,
        *,
        extra_retained_tokens: int = 0,
        prefix_cacheable: bool = True,
        same_step_hits: bool = True,
        max_admission_blocks: int = 0,
    ) -> ManagerConfig: ...
    @staticmethod
    def dflash_sliding_window(
        block_size: int,
        window_size: int,
        *,
        extra_retained_tokens: int = 0,
        tail_tokens: int = 0,
        prefix_cacheable: bool = True,
        same_step_hits: bool = True,
        max_admission_blocks: int = 0,
    ) -> ManagerConfig: ...
    @staticmethod
    def sparse_sliding_window(
        block_size: int,
        window_size: int,
        *,
        extra_retained_tokens: int = 0,
        tail_tokens: int = 0,
        prefix_cacheable: bool = True,
        same_step_hits: bool = True,
        max_admission_blocks: int = 0,
    ) -> ManagerConfig: ...
    @staticmethod
    def chunked_local(
        block_size: int, chunk_size: int, *, max_admission_blocks: int = 0
    ) -> ManagerConfig: ...
    @staticmethod
    def circular_buffer(block_size: int) -> ManagerConfig: ...
    @staticmethod
    def cross_attention(
        block_size: int, *, max_admission_blocks: int = 0
    ) -> ManagerConfig: ...
    @staticmethod
    def mamba(
        block_size: int,
        *,
        enable_prefix_caching: bool = False,
        num_speculative_blocks: int = 0,
        num_prefill_checkpoint_blocks: int = 0,
        prefill_checkpoint_alignment: int | None = None,
        shared_prefix_checkpoint: bool = False,
        max_admission_blocks: int = 0,
    ) -> ManagerConfig: ...

class KVCacheManagerCore:
    def __init__(
        self,
        num_blocks: int,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        num_hash_lookahead_tokens: int,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        needs_kv_cache_zeroing: bool,
        track_metrics: bool,
        track_events: bool,
        retention_interval: int | None,
        manager_configs: Sequence[ManagerConfig],
        lookup_group_ids: Sequence[int | None] | None = None,
    ) -> None: ...
    def match_prefix(
        self,
        block_hashes: Sequence[bytes],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[NativeBlockView, int, int]: ...
    def match_prefix_per_group(
        self,
        block_hashes: Sequence[bytes],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[NativeBlockView, list[int]]: ...
    def probe_prefix(
        self,
        block_hashes: Sequence[bytes],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> int: ...
    def extend_cached_prefix(
        self,
        block_hashes: Sequence[bytes],
        num_tokens: int,
        max_tokens: int,
    ) -> int: ...
    def truncate_view(
        self, view: NativeBlockView, num_computed_tokens: int
    ) -> NativeBlockView: ...
    def allocate_slots(
        self,
        request: KVCacheRequest,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: ComputedBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        watermark_blocks: int = 0,
        skip_zeroing_group_ids: Sequence[int] | None = None,
        num_decode_step_tokens: int = 0,
    ) -> tuple[list[int], ...] | NativeBlockView | None: ...
    def cache_blocks(
        self,
        request_id: str,
        block_hashes: Sequence[bytes],
        num_tokens: int,
        num_prompt_tokens: int | None = None,
        shared_prefix_boundary: int = 0,
        req_num_computed_tokens: int = 0,
    ) -> None: ...
    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None: ...
    def cache_retained_blocks(
        self,
        request_id: str,
        block_hashes: Sequence[bytes] | None = None,
        processed_computed_tokens: int = 0,
        num_prompt_tokens: int | None = None,
    ) -> None: ...
    def free(
        self,
        request_id: str,
        block_hashes: Sequence[bytes] | None = None,
        processed_computed_tokens: int = 0,
        num_prompt_tokens: int | None = None,
        shared_prefix_boundary: int = 0,
        is_finished_normally: bool = False,
    ) -> None: ...
    def pop_blocks_for_free(
        self,
        request_id: str,
        block_hashes: Sequence[bytes] | None = None,
        processed_computed_tokens: int = 0,
        num_prompt_tokens: int | None = None,
        shared_prefix_boundary: int = 0,
        is_finished_normally: bool = False,
    ) -> list[int]: ...
    def free_block_ids(self, block_ids: Sequence[int]) -> None: ...
    def touch_block_ids(self, block_ids: Sequence[int]) -> None: ...
    def unpin_block_ids(self, block_ids: Sequence[int]) -> None: ...
    def deprioritize_block_ids(
        self, block_ids: Sequence[int], cached_only: bool = False
    ) -> None: ...
    def get_cached_block_id(self, block_hash: bytes, group_id: int) -> int | None: ...
    def get_cached_block(
        self, block_hash: bytes, group_ids: Sequence[int]
    ) -> list[int] | None: ...
    def is_block_unmaterialized(self, block_id: int) -> bool: ...
    def num_uncached_free_blocks(self, limit: int) -> int: ...
    def free_queue_block_ids(self) -> list[int]: ...
    def export_request_blocks(
        self, request_id: str, expected_generation: int | None = None
    ) -> tuple[bytes, list[int]]: ...
    def request_unhashed_block_ids(
        self,
        request_id: str,
        include_nulls: bool,
        expected_generation: int | None = None,
    ) -> list[list[int]]: ...
    def request_hashed_block_counts(
        self, request_id: str, expected_generation: int | None = None
    ) -> list[int]: ...
    def filter_unhashed_view(
        self, view: NativeBlockView, include_nulls: bool
    ) -> list[list[int]]: ...
    def count_hashed_view(self, view: NativeBlockView) -> list[int]: ...
    def get_block_ids(
        self, request_id: str, expected_generation: int | None = None
    ) -> list[list[int]]: ...
    def get_block_ids_from_token(
        self, request_id: str, start_token: int
    ) -> list[list[int]]: ...
    def get_block_ids_from_first_of(
        self, request_id: str, block_ids: Sequence[Sequence[int]]
    ) -> list[list[int]] | None: ...
    def get_group_block_ids(
        self, request_id: str, group_id: int, expected_generation: int | None = None
    ) -> list[int] | None: ...
    def request_generation(self, request_id: str) -> int | None: ...
    def has_request(self, request_id: str) -> bool: ...
    def num_requests(self) -> int: ...
    def request_ids(self) -> list[str]: ...
    def get_num_cached_blocks(self, request_id: str, group_id: int) -> int | None: ...
    def num_cached_entries(self, group_id: int) -> int: ...
    def allocate_raw_blocks(self, count: int) -> list[int]: ...
    def get_block_metadata(
        self, block_id: int
    ) -> tuple[int, tuple[int, bytes] | None, int]: ...
    def get_secondary_block_hashes(self, block_id: int) -> list[tuple[int, bytes]]: ...
    def next_free_block_id(self, cursor: int | None = None) -> int | None: ...
    def get_block_hash_info(
        self, block_id: int
    ) -> tuple[tuple[int, bytes] | None, list[tuple[int, bytes]], int]: ...
    def next_free_block_hash_info(
        self, cursor: int | None = None
    ) -> tuple[int, tuple[int, bytes] | None, list[tuple[int, bytes]], int] | None: ...
    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
        total_computed_tokens: int = 0,
        num_local_computed_tokens: int = 0,
        computed_blocks: ComputedBlocks | None = None,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        apply_admission_cap: bool = False,
        reachable_boundaries: Sequence[int] | None = None,
    ) -> int: ...
    def defers_hit(self, computed_blocks: ComputedBlocks) -> bool: ...
    def num_recyclable_hit_blocks(self, computed_blocks: ComputedBlocks) -> int: ...
    def estimate_cached_tokens(self, request_id: str) -> int: ...
    def evict_blocks(self, block_ids: Sequence[int]) -> None: ...
    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None: ...
    def reset_prefix_cache(self) -> bool: ...
    def new_step_starts(self) -> None: ...
    def take_new_block_ids(self) -> list[int]: ...
    def take_pending_cow_copies(self) -> list[tuple[int, int]]: ...
    def take_pending_prefill_checkpoints(
        self,
    ) -> list[tuple[int, list[tuple[str, int, int]]]]: ...
    def take_pending_boundary_state_offloads(
        self,
    ) -> list[tuple[str, int, int, int]]: ...
    def finalize_partial_tail_offloads(
        self,
        request_id: str,
        num_computed_tokens: int,
        num_in_flight_tokens: int,
    ) -> list[tuple[int, int, int]]: ...
    def take_metrics_ops(self) -> list[tuple[int, int]]: ...
    def take_raw_events(self) -> list[RawKVCacheEvent]: ...
    def take_triggered_reuse_ids(self) -> list[int]: ...
    def get_num_skipped_tokens(
        self, group_id: int, num_computed_tokens: int
    ) -> int: ...
    def record_blocks_for_zeroing(self, request_id: str, start_token: int) -> None: ...
    @property
    def block_table_version(self) -> int: ...
    @property
    def full_attention_group_id(self) -> int | None: ...
    @property
    def num_free_blocks(self) -> int: ...
    @property
    def usage(self) -> float: ...
