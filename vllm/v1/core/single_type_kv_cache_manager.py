# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final

from vllm.distributed.kv_events import MEDIUM_CPU
from vllm.utils.gc_utils import untracked_list
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    resolve_block_hashes,
)
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator

# Sentinel value in `MambaManager._tips` marking a cached tip that has already
# been extended once (retained as a one-turn rollback fallback).
_FALLBACK_TIP: Final = BlockHash(b"")


class SingleTypeKVCacheManager(ABC):
    """An abstract base class for a manager that handle the kv cache management
    logic of one specific type of attention layer.
    """

    @dataclass(frozen=True, slots=True)
    class Params:
        """The manager's allocation parameters; managers without any inherit
        this empty set. Subclasses must stay frozen dataclasses so configs
        hash and compare by value."""

    # Whether the worker computes a per-token slot mapping for the group. Groups
    # that address their pages themselves (raw storage, ring buffers) take none.
    uses_slot_mapping: ClassVar[bool] = True

    block_table_token_alignment: ClassVar[int | None] = 128

    supports_fine_grained_hash_lookup: ClassVar[bool] = False

    # Whether a prefix hit ending inside a block leaves that block's tokens
    # below the hit unwritten (the block is backed fresh, not copied). Such a
    # block holds no valid content under its hash, so KV connectors must not
    # store it for later hits.
    leaves_partial_hit_head_unwritten: ClassVar[bool] = False

    # Whether worker-side KV cache zeroing applies to this manager's blocks.
    zeroes_new_blocks: ClassVar[bool] = True

    # Keep this group's longer prefix until external cache lookup completes.
    retains_longer_hit: bool = False

    @classmethod
    def config(cls, **params: Any) -> ManagerConfig:
        """This manager's policy with `Params(**params)`."""
        return ManagerConfig(cls, cls.Params(**params))

    @classmethod
    def layer_config(cls, spec: KVCacheSpec, **params: Any) -> KVCacheLayerConfig:
        """A layer whose KV cache this manager allocates with `Params(**params)`."""
        return KVCacheLayerConfig(cls.config(**params), spec)

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        """Whether groups managed by this policy participate in prefix caching."""
        return True

    @classmethod
    def prefix_replay_tokens(cls, config: ManagerConfig) -> int:
        """Tokens replayed before a prefix hit (DeepSeek-V4.1 bounded replay)."""
        return 0

    @classmethod
    def sliding_window_reach(cls, config: ManagerConfig) -> int:
        """Tokens before a step's first position to keep readable; 0 means no limit."""
        return 0

    @classmethod
    def hit_start_block(
        cls, config: ManagerConfig, num_request_tokens: int, block_size: int
    ) -> int:
        """First block a prefix hit for a request of `num_request_tokens`
        tokens reads; a lookup can skip the blocks below it."""
        return 0

    @classmethod
    def can_share_block_table(cls, specs: Sequence[KVCacheSpec]) -> bool:
        """Whether layers with these layouts can share one block table, given
        they already share this manager's policy, block size and DCP sharding."""
        return True

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        """Per-request admission cap in blocks, for managers that recycle blocks.

        Single source of truth for both startup pool sizing
        (`max_allocated_blocks_per_request`) and the runtime admission gate, so requests
        admitted by startup can also be admitted at runtime. `None` means no
        cap: the request holds every block until it finishes.
        """
        return None

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        """The most blocks one request can hold at once in a group."""
        max_model_len = vllm_config.model_config.max_model_len
        max_blocks = cls.max_admission_blocks(
            config,
            block_size,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            max_model_len=max_model_len,
        )
        if max_blocks is not None:
            return max_blocks
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_sharded and dcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size)
        return cdiv(max_model_len, block_size)

    @classmethod
    def max_num_blocks_per_req(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
        max_len: int,
    ) -> int:
        """The number of block table entries needed per request, i.e. the row
        length of the worker-side block table for a group.

        Args:
            config: The group's manager config.
            block_size: The group's block size.
            dcp_sharded: Whether DCP shards the group's token positions.
            vllm_config: The vllm config.
            max_len: The maximum sequence length to size for, including the
                encoder length for encoder-decoder models.

        """
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        kv_shard_count = dcp_world_size if dcp_sharded else 1
        return cdiv(max_len, block_size * kv_shard_count)

    @property
    def has_positionally_stable_blocks(self) -> bool:
        """Whether positional offload scans can follow this block table.

        True means already-scanned indices will not be reused for a different
        token range. Managers may still null blocks that left their retention
        window, as long as the cursor's positional history remains valid.
        """
        return True

    def __init__(
        self,
        kv_cache_group: KVCacheGroup,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        needs_kv_cache_zeroing: bool = False,
        max_admission_blocks_per_request: int | None = None,
        retention_interval: int | None = None,
    ) -> None:
        """Initializes the SingleTypeKVCacheManager.

        Args:
            kv_cache_group: The KV cache group this manager allocates for.
            block_pool: The block pool.
            enable_caching: Whether prefix caching is enabled.
            kv_cache_group_id: The id of the kv cache group of this manager.
            scheduler_block_size: The scheduling granularity (LCM of all group
                block sizes); a multiple of this manager's `block_size`.
            dcp_world_size: Decode context parallel world size.
            needs_kv_cache_zeroing: Whether worker-side KV cache zeroing needs
                newly allocated block IDs from this manager.
            max_admission_blocks_per_request: Recycling-aware per-request
                block cap used by `get_num_blocks_to_allocate`. Only set for
                managers that recycle blocks across chunks (SWA,
                chunked-local); `None` (the default) means no cap, which is
                correct for full-attention-style managers that hold every
                block until the request finishes.
            retention_interval: The prefix-cache retention interval; `None`
                is dense (see `cache_blocks`).

        """
        self.manager_config = kv_cache_group.manager_config
        self.scheduler_block_size = scheduler_block_size
        # Hybrid fine-grained lookup may lower this after all participating
        # managers have been validated by the coordinator.
        self.cache_hit_alignment_tokens = scheduler_block_size
        # The block size for this manager; used for actual block allocation.
        self.dcp_world_size = dcp_world_size if kv_cache_group.dcp_sharded else 1
        # The group's block size before DCP scaling.
        self.group_block_size = kv_cache_group.block_size
        self.block_size = kv_cache_group.block_size * self.dcp_world_size
        self.block_pool = block_pool
        self.enable_caching = enable_caching
        self.retention_interval = retention_interval
        self.max_admission_blocks_per_request = max_admission_blocks_per_request
        # Record newly allocated block ids only when worker-side zeroing will
        # consume them and this manager's blocks get zeroed.
        self._record_new_block_ids = needs_kv_cache_zeroing and self.zeroes_new_blocks
        self.new_block_ids: list[int] = []

        # Mapping from request ID to blocks to track the blocks allocated
        # for each request, so that we can free the blocks when the request
        # is finished. Blocks hold no strong reference back to these lists or
        # their owner, so the lists cannot be part of a cycle and are hidden from
        # the cyclic GC, which would otherwise visit every block of every request.
        self.req_to_blocks: defaultdict[str, list[KVCacheBlock]] = defaultdict(
            untracked_list
        )

        # {req_id: The number of cached blocks for this given request}
        # This is used to track the number of cached blocks for each request.
        # This is only used to track the RUNNING requests, we do not track the
        # data for preempted ones.
        self.num_cached_block: dict[str, int] = {}

        self.kv_cache_group_id = kv_cache_group_id
        self._null_block = block_pool.null_block
        # ``CacheConfig.enable_mamba_shared_prefix_checkpoint``, narrowed and set
        # by ``KVCacheManager``; only a prefix-caching Mamba group ever gets it.
        self.shared_prefix_checkpoint = False
        # Partial-hit copy-on-write bookkeeping. Populated only by fine-grained
        # managers (full attention, mamba); harmlessly empty elsewhere.
        self._partial_hit_reqs: dict[str, tuple[int, KVCacheBlock]] = {}
        self._pending_cow_copies: list[tuple[KVCacheBlock, KVCacheBlock]] = []
        # Boundary-state offload hand-off for external KV connectors. A mamba
        # block table is not append-only (interior states are
        # nulled/freed and speculative blocks relocate in place), so a
        # connector cannot resolve its state blocks positionally. Record
        # (request, group, block, exact token boundary) for each committed
        # boundary state so a connector can offload the right block under the
        # right hash. Populated only by mamba.
        self._pending_boundary_state_offloads: list[
            tuple[str, int, KVCacheBlock, int]
        ] = []

    @classmethod
    def _get_num_evictable_blocks(cls, blocks: Sequence[KVCacheBlock]):
        return sum(blk.ref_cnt == 0 and not blk.is_null for blk in blocks)

    def _has_partial_local_hit(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
    ) -> bool:
        # The local prefix-cache hit ends inside one of this manager's
        # blocks: the shared tail block needs CoW.
        return (
            len(new_computed_blocks) > 0
            and num_local_computed_tokens % self.block_size != 0
        )

    def has_unmaterialized_hit(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
    ) -> bool:
        """Whether adopting `new_computed_blocks` would read a block whose
        contents are not yet materialized on device before forward()."""
        # Full-block attention hits can share blocks written later in the same
        # step (reshape_and_cache runs before attention), but partial hits
        # trigger pre-forward CoW and require an already-materialized source.
        return self._has_partial_local_hit(
            new_computed_blocks, num_local_computed_tokens
        ) and self.block_pool.is_block_unmaterialized(new_computed_blocks[-1])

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
        """Get the number of blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            total_computed_tokens: Include both local and external computed
                tokens.
            num_local_computed_tokens: The number of local prefix-cache computed
                tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, clamp by `num_required_blocks` by
                `max_admission_blocks_per_request`for recycling-aware specs
                (SWA, chunked-local).
            prefill_end: The token index the request's prefill ends at, the
                same value the scheduler splits chunks against. Mamba uses it
                to exclude decode/spec-verify steps from prefill checkpoint
                selection (while `retention_interval` controls sparse vs dense
                retention).

        Returns:
            The number of blocks to allocate.

        """
        num_required_blocks = cdiv(num_tokens, self.block_size)
        if apply_admission_cap and self.max_admission_blocks_per_request is not None:
            # Recycling-aware specs (SWA, chunked-local) cap the per-request
            # reservation here so admission matches the startup pool sizer
            # (`max_admission_blocks`). `remove_skipped_blocks` runs from
            # `allocate_slots` before each chunk's `get_num_blocks_to_allocate`,
            # so per-request peak real-held blocks <= this cap, which keeps
            # `sum(reservations) <= pool` <=> `sum(peak_real_held) <= pool`.
            # Drift between the two would re-introduce the deadlock from
            # issue #39734 or, worse, mid-prefill OOM.
            num_required_blocks = min(
                num_required_blocks, self.max_admission_blocks_per_request
            )
        num_req_blocks = len(self.req_to_blocks.get(request_id, ()))
        num_unbacked_blocks = self._num_unbacked_leading_blocks(num_tokens_main_model)

        if request_id in self.num_cached_block:
            # Fast-path: a running request won't have any new prefix-cache hits.
            assert len(new_computed_blocks) == 0
            # NOTE: With speculative decoding, request's blocks may be allocated
            # for draft tokens which are later rejected. In this case,
            # num_required_blocks may be smaller than num_req_blocks.
            return max(
                num_required_blocks - max(num_req_blocks, num_unbacked_blocks), 0
            )

        num_skipped_tokens = self.get_num_skipped_tokens(total_computed_tokens)
        num_local_computed_blocks = len(new_computed_blocks) + num_req_blocks
        # Number of whole blocks that are skipped by the attention window.
        # If nothing is skipped, this is 0.
        num_skipped_blocks = num_skipped_tokens // self.block_size
        # We need blocks for the non-skipped suffix. If there are still
        # local-computed blocks inside the window, they contribute to the
        # required capacity; otherwise, skipped blocks dominate.
        num_new_blocks = max(
            num_required_blocks
            - max(num_skipped_blocks, num_local_computed_blocks, num_unbacked_blocks),
            0,
        )

        # Among the `new_computed_blocks`, the first `num_skipped_blocks` worth
        # of blocks are skipped; `num_req_blocks` of those may already be in
        # `req_to_blocks`, so only skip the remainder from `new_computed_blocks`.
        num_skipped_new_computed_blocks = max(0, num_skipped_blocks - num_req_blocks)

        # If a computed block is an eviction candidate (in the free queue and
        # ref_cnt == 0), it will be removed from the free queue when touched by
        # the allocated request, so we must count it in the free-capacity check.
        num_evictable_blocks = self._get_num_evictable_blocks(
            new_computed_blocks[num_skipped_new_computed_blocks:]
        )
        if self._has_partial_local_hit(new_computed_blocks, num_local_computed_tokens):
            # Reserve the extra block that allocate_new_blocks pulls for the
            # partial-hit CoW redirect.
            num_new_blocks += 1
        return num_new_blocks + num_evictable_blocks

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """Add the locally cached (prefix-hit) blocks to the request:
        1. Touch the computed blocks (paired with adding them to `req_blocks`)
           so their ref_cnt exactly tracks the referencing requests.
        1.5. (Optional) For sliding window, skipped blocks are padded with nulls.
        2. Add the remaining computed blocks.

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.

        """
        # The coordinator only calls this for first-time allocations (running
        # requests are short-circuited there), so the request has no blocks yet.
        req_blocks = self.req_to_blocks[request_id]
        assert len(req_blocks) == 0
        num_total_computed_tokens = (
            num_local_computed_tokens + num_external_computed_tokens
        )
        num_skipped_tokens = self.get_num_skipped_tokens(num_total_computed_tokens)
        num_skipped_blocks = num_skipped_tokens // self.block_size
        if num_skipped_blocks > 0:
            # It is possible that all new computed blocks are skipped when
            # num_skipped_blocks > len(new_computed_blocks).
            new_computed_blocks = new_computed_blocks[num_skipped_blocks:]

        # Touch the computed blocks to make sure they won't be evicted.
        if self.enable_caching:
            self.block_pool.touch(new_computed_blocks)
        else:
            assert not any(new_computed_blocks), (
                "Computed blocks should be empty when prefix caching is disabled"
            )

        # Skip blocks are padded with null blocks.
        req_blocks.extend([self._null_block] * num_skipped_blocks)
        # Add the remaining computed blocks.
        req_blocks.extend(new_computed_blocks)
        # All cached hits (including skipped nulls) are already cached; mark
        # them so cache_blocks() will not try to re-cache blocks that already
        # have a block_hash set.
        self.num_cached_block[request_id] = len(req_blocks)
        if self._has_partial_local_hit(new_computed_blocks, num_local_computed_tokens):
            # Record the partial tail for the CoW redirect in
            # allocate_new_blocks; cap the cached count at the full blocks so
            # cache_blocks() re-caches the private copy once full.
            block_idx = num_local_computed_tokens // self.block_size
            self._partial_hit_reqs[request_id] = (block_idx, new_computed_blocks[-1])
            self.num_cached_block[request_id] = block_idx

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        """Allocate new blocks for external (KV-connector) computed tokens.

        Must run only after every group's local blocks have been touched via
        `add_local_computed_blocks`, so this group's `get_new_blocks` cannot
        evict another group's cache-hit blocks (issue #33775).

        Args:
            request_id: The request ID.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
            record_for_zeroing: Whether the new blocks need zeroing. False when
                the load writes them after this step, which zeroing would race.
            num_tokens_main_model: The target-token end of the step this load
                belongs to, as for `allocate_new_blocks`.

        """
        num_total_computed_tokens = (
            num_local_computed_tokens + num_external_computed_tokens
        )
        num_skipped_tokens = self.get_num_skipped_tokens(num_total_computed_tokens)
        if num_skipped_tokens > 0:
            # Some external computed tokens may be skipped too.
            num_external_computed_tokens = min(
                num_total_computed_tokens - num_skipped_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens <= 0:
            return

        req_blocks = self.req_to_blocks[request_id]
        num_computed_blocks = cdiv(num_total_computed_tokens, self.block_size)
        # Connectors skip the nulls and load only the backed blocks.
        num_null_blocks = min(
            self._num_unbacked_leading_blocks(num_tokens_main_model),
            num_computed_blocks,
        ) - len(req_blocks)
        req_blocks.extend([self._null_block] * max(num_null_blocks, 0))
        num_new_blocks = max(0, num_computed_blocks - len(req_blocks))
        allocated_blocks = self.block_pool.get_new_blocks(num_new_blocks)
        req_blocks.extend(allocated_blocks)
        if self._record_new_block_ids and record_for_zeroing:
            self.new_block_ids.extend(b.block_id for b in allocated_blocks)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        """Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.

        Returns:
            The new allocated blocks.

        """
        cow_blocks: list[KVCacheBlock] = []
        if request_id in self._partial_hit_reqs:
            # Partial hit: redirect the shared tail to a private CoW block.
            # Replacing in place keeps the length-based allocation below
            # correct; the extra block was reserved by
            # get_num_blocks_to_allocate.
            block_idx, source_block = self._partial_hit_reqs.pop(request_id)
            cow_block = self.block_pool.get_new_blocks(1)[0]
            self._apply_cow(request_id, block_idx, source_block, cow_block)
            self.new_block_ids.append(cow_block.block_id)
            cow_blocks.append(cow_block)

        req_blocks = self.req_to_blocks[request_id]
        # The nulls are new block-table entries the worker must append too.
        null_blocks = [self._null_block] * max(
            self._num_unbacked_leading_blocks(num_tokens_main_model) - len(req_blocks),
            0,
        )
        req_blocks.extend(null_blocks)
        num_required_blocks = cdiv(num_tokens, self.block_size)
        num_new_blocks = num_required_blocks - len(req_blocks)
        if num_new_blocks <= 0:
            return null_blocks + cow_blocks
        else:
            new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
            req_blocks.extend(new_blocks)
            if self._record_new_block_ids:
                self.new_block_ids.extend(b.block_id for b in new_blocks)
            return null_blocks + cow_blocks + new_blocks

    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:
        """Leading blocks that allocations, including external-token ones,
        leave null beyond the attention skip."""
        return 0

    @property
    def records_new_block_ids(self) -> bool:
        """Whether this manager's new blocks are zeroed by the worker."""
        return self._record_new_block_ids

    def take_new_block_ids(self) -> list[int]:
        """Drain and return block IDs allocated since the last call."""
        ids = self.new_block_ids
        self.new_block_ids = []
        return ids

    def take_pending_cow_copies(
        self,
    ) -> list[tuple[KVCacheBlock, KVCacheBlock]]:
        """Drain pending CoW source and destination block pairs."""
        pending_copies = self._pending_cow_copies
        self._pending_cow_copies = []
        return pending_copies

    def estimate_cached_tokens(self, request_id: str) -> int:
        """Estimate the longest hashed token prefix for `request_id`."""
        for block in reversed(self.req_to_blocks.get(request_id, ())):
            if block.block_hash_num_tokens:
                return block.block_hash_num_tokens
        return 0

    def take_pending_boundary_state_offloads(
        self,
    ) -> list[tuple[str, int, KVCacheBlock, int]]:
        """Drain producer boundary-state hand-offs.

        Entries are `(req_id, group_id, block, boundary_tokens)`.

        Only mamba populates this. The blocks are not kept alive by
        the request block table for the whole request, so a caller that reads
        them asynchronously must pin them first.
        """
        pending = self._pending_boundary_state_offloads
        self._pending_boundary_state_offloads = []
        return pending

    def finalize_partial_tail_offload(
        self,
        request_id: str,
        num_computed_tokens: int,
        num_in_flight_tokens: int,
    ) -> tuple[int, KVCacheBlock, int] | None:
        """Finalize a producer partial tail when its request finishes."""
        return None

    def _apply_cow(
        self,
        request_id: str,
        block_idx: int,
        source_block: KVCacheBlock,
        cow_block: KVCacheBlock,
    ) -> None:
        """Redirect a partial prefix-cache hit to a private CoW block.

        Both copy endpoints stay retained until the copy has run on the worker,
        so a same-step free cannot recycle them: `source_block` keeps its
        hit-ref, `cow_block` takes an extra ref beyond the one handed to the
        request.
        """
        req_blocks = self.req_to_blocks[request_id]
        assert block_idx < len(req_blocks)
        assert req_blocks[block_idx] is source_block
        assert not source_block.is_null and source_block.ref_cnt > 0
        assert not self.block_pool.is_block_unmaterialized(source_block), (
            "CoW source block is not yet materialized on device"
        )
        req_blocks[block_idx] = cow_block
        self._pending_cow_copies.append((source_block, cow_block))
        cow_block.ref_cnt += 1

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        """Cache the blocks for the request.

        Args:
            request: The request.
            num_tokens: The total number of tokens that need to be cached
                (including tokens that are already cached).
            retention_interval: Sparse local-checkpoint granularity. `None`
                keeps dense checkpointing; `0` keeps only semantic boundaries
                (replay / shared-prefix); a positive multiple of
                `scheduler_block_size` keeps a tail once per that-sized segment
                (SWA only; Mamba accepts only `None` or `0`).
            replay_boundaries: Positions a later request replaying this prompt
                can resume at, from `replay_boundaries`.

        """
        if not self.prefix_cacheable(self.manager_config):
            return
        num_cached_blocks = self.num_cached_block.get(request.request_id, 0)
        num_hashed_tokens = len(request.block_hashes) * self.block_pool.hash_block_size
        num_full_blocks = min(num_tokens, num_hashed_tokens) // self.block_size

        if num_cached_blocks >= num_full_blocks:
            return

        # Token boundaries whose reachable tail must be retained under sparse
        # retention: every position a replaying sibling can resume at (see
        # ``replay_boundaries``) and any detected shared-prefix junction.
        reachable_boundaries = [*replay_boundaries]
        if request.shared_prefix_boundary:
            reachable_boundaries.append(request.shared_prefix_boundary)

        block_mask = self.reachable_block_mask(
            start_block=num_cached_blocks,
            end_block=num_full_blocks,
            alignment_tokens=self.cache_hit_alignment_tokens,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            retention_interval=retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=self.dcp_world_size,
        )
        block_mask = self._refine_block_mask(
            request, num_cached_blocks, num_full_blocks, block_mask
        )
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=self.req_to_blocks[request.request_id],
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=block_mask,
        )

        self.num_cached_block[request.request_id] = num_full_blocks

    def _refine_block_mask(
        self,
        request: Request,
        start_block: int,
        end_block: int,
        block_mask: list[bool] | None,
    ) -> list[bool] | None:
        """Refine `block_mask` for blocks `[start_block, end_block)`, which
        get the full-block hash for their position, when a block may hold
        another state."""
        return block_mask

    def _cache_prompt_tail_block(self, request: Request, num_tokens: int) -> None:
        """Cache the prompt tail when it ends inside a cache block.

        Only the final prompt hash boundary is registered as a partial
        prefix-cache entry; intermediate hash boundaries inside the same cache
        block are intentionally skipped.
        """
        hash_block_size = self.block_pool.hash_block_size
        boundary_tokens = min(
            get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
                alignment_tokens=hash_block_size,
            ),
            len(request.block_hashes) * hash_block_size,
        )
        if boundary_tokens <= 0 or boundary_tokens > num_tokens:
            return
        if boundary_tokens % self.block_size == 0:
            return

        blocks = self.req_to_blocks[request.request_id]
        block_idx = boundary_tokens // self.block_size
        if block_idx >= len(blocks):
            return
        self.block_pool.cache_partial_block(
            request=request,
            block=blocks[block_idx],
            num_tokens=boundary_tokens,
            kv_cache_group_id=self.kv_cache_group_id,
            block_size=self.block_size,
        )

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        """Per-block mask for `cache_full_blocks`. `None` means cache
        every (non-null) block — the default for full attention.

        Subclasses with sparse hit semantics (SWA / Mamba) override this to skip
        blocks that can never serve a hit at any alignment-aligned prefix length.
        `reachable_boundaries` are token positions whose reachable tail must be
        retained; the base (dense) policy ignores them.
        `final_segment_end_block` is the exclusive end of the request's final
        segment. It may be later than `end_block` while prefill is still in
        progress. Sparse managers may keep its reachable tail. The
        base policy already keeps every block, so it ignores this value.
        """
        return None

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        """Detach the request's block table without releasing its references.

        Args:
            request_id: The request ID.

        Returns:
            The request's block table: block `i` covers tokens
            `[i * block_size, (i + 1) * block_size)`; skipped blocks are
            null.

        """
        # Default to [] in case a request is freed (aborted) before alloc.
        req_blocks = self.req_to_blocks.pop(request_id, [])
        self.num_cached_block.pop(request_id, None)
        self._partial_hit_reqs.pop(request_id, None)
        return req_blocks

    def cache_retained_blocks(self, request: Request) -> None:
        """Cache blocks retained until the request stops computing."""
        return None

    def cache_blocks_on_free(self, request: Request) -> None:
        """Cache blocks that are only retained once the request is freed."""
        return None

    def reset_prefix_cache(self) -> None:
        """Reset any per-manager prefix-cache metadata."""
        return None

    @classmethod
    @abstractmethod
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
        """Get the longest cache hit prefix of the blocks that is not longer than
        `max_length`. The prefix should be a common prefix hit for all the
        kv cache groups in `kv_cache_group_ids`. If no cache hit is found,
        return an empty list.

        Args:
            block_hashes: The block hashes of the request.
            max_length: The maximum length of the cache hit prefix.
            kv_cache_group_ids: The ids of the kv cache groups.
            block_pool: The block pool.
            block_size: The groups' block size.
            manager_config: The groups' manager config.
            alignment_tokens: The returned cache hit length (in tokens) should
                be a multiple of this value (in tokens). By default, it should
                be set to the block_size.
            dcp_world_size: The world size of decode context parallelism.
            num_request_tokens: The length of the request being looked up, for
                managers whose hit rule depends on where it ends. `None`
                means `max_length`.

        Returns:
            A tuple containing cached blocks and the exact cache-hit length in
            tokens. The cached block tuple has skipped blocks replaced by null
            blocks for each kv cache group in `kv_cache_group_ids`.
            For example, sliding window manager should return a list like
            ([NULL, NULL, KVCacheBlock(7), KVCacheBlock(8)]) for block size 4
            and sliding window 8 and len(kv_cache_group_ids) = 1.

        """
        raise NotImplementedError

    def _remove_blocks_in_range(
        self,
        request_id: str,
        first_block: int,
        last_block: int,
    ) -> None:
        """Free blocks in `[first_block, last_block)` and replace with null_block.

        Iterates backward so newly-evictable tail blocks are reached even after
        earlier blocks in the range were nulled in a prior call.
        """
        if request_id not in self.req_to_blocks:
            return
        if first_block >= last_block:
            return
        blocks = self.req_to_blocks[request_id]
        last_block = min(last_block, len(blocks))

        freed: list[KVCacheBlock] = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i] == self._null_block:
                break
            freed.append(blocks[i])
            blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Remove and free blocks no longer needed for attention computation.

        The removed blocks should be replaced by null_block.

        This function depends on `get_num_skipped_tokens`, which need to be implemented
        differently for each attention type.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length for attention types (e.g.
                R-SWA) that evict a middle gap rather than a head prefix. Ignored
                by the default implementation.

        """
        del num_prompt_tokens
        # Remove the blocks that will be skipped during attention computation.
        num_skipped_tokens = self.get_num_skipped_tokens(processed_computed_tokens)
        if num_skipped_tokens <= 0:
            # This indicates that ALL tokens are inside attention window.
            # Thus we do not need to free any blocks outside attention window.
            # A typical case is full attention that we never free any token
            # before the request is finished.
            return
        blocks = self.req_to_blocks[request_id]
        num_skipped_blocks = num_skipped_tokens // self.block_size
        # `num_skipped_tokens` may include tokens that haven't been allocated yet
        # (e.g., when the attention window moves into the external computed tokens
        # range), so we must cap to the number of blocks that currently exist for
        # this request.
        num_skipped_blocks = min(num_skipped_blocks, len(blocks))
        self._remove_blocks_in_range(request_id, 0, num_skipped_blocks)

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """Get the number of tokens that will be skipped for attention computation.

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.

        """
        # The default behavior is to not skip any tokens.
        return 0

    def new_step_starts(self) -> None:
        self.block_pool.new_step_starts()

    def defers_hit(self, new_computed_blocks: Sequence[KVCacheBlock]) -> bool:
        """Whether a hit must wait a step because this step's forward fills
        a block this group cannot read in the same step."""
        return False


class FullAttentionManager(SingleTypeKVCacheManager):
    supports_fine_grained_hash_lookup: ClassVar[bool] = True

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
        if dcp_world_size > 1:
            # DCP shards each block's KV across ranks; hashes must be viewed at
            # the sharded block size.
            block_size *= dcp_world_size
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )

        # Fine-grained mode (alignment_tokens == hash_block_size <
        # block_size): resolve_block_hashes kept the raw hash-granularity
        # list so interior boundaries can be probed.
        fine_grained = (
            alignment_tokens < block_size and block_size % alignment_tokens == 0
        )
        if fine_grained:
            # list or lazy BlobBlockHashes view
            assert isinstance(block_hashes, Sequence)
            full_block_hashes: BlockHashList = BlockHashListWithBlockSize(
                block_hashes, alignment_tokens, block_size
            )
        else:
            full_block_hashes = block_hashes

        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(len(kv_cache_group_ids))
        )
        # Phase 1: longest run of cached full blocks from the start. A missing
        # block implies every later block misses too (chained hashes).
        for block_hash in itertools.islice(full_block_hashes, max_length // block_size):
            cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
            if not cached_block:
                break
            for computed, cached in zip(computed_blocks, cached_block):
                computed.append(cached)
        hit_length = len(computed_blocks[0]) * block_size

        # Phase 2 (fine-grained only): extend into the first non-full block by
        # probing its interior hash boundaries high-to-low (longest hit first).
        if fine_grained:
            # list or lazy BlobBlockHashes view
            assert isinstance(block_hashes, Sequence)
            scale_factor = block_size // alignment_tokens
            first_partial_idx = len(computed_blocks[0]) * scale_factor
            max_partial_idx = min(
                first_partial_idx + scale_factor - 1,
                max_length // alignment_tokens,
                len(block_hashes),
            )
            for fine_idx in range(max_partial_idx - 1, first_partial_idx - 1, -1):
                cached_tail = block_pool.get_cached_block(
                    block_hashes[fine_idx], kv_cache_group_ids
                )
                if not cached_tail:
                    continue
                for computed, cached in zip(computed_blocks, cached_tail):
                    computed.append(cached)
                hit_length = (fine_idx + 1) * alignment_tokens
                break

        hit_length -= hit_length % alignment_tokens
        num_blocks = cdiv(hit_length, block_size)
        for computed in computed_blocks:
            del computed[num_blocks:]
        return computed_blocks, hit_length

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )
        hash_block_size = self.block_pool.hash_block_size
        if self.block_size == hash_block_size:
            return
        self._cache_prompt_tail_block(request, num_tokens)


class RSWAManager(FullAttentionManager):
    """KV cache manager for Reference Sliding Window Attention (R-SWA).

    When `num_prompt_tokens` is supplied to `remove_skipped_blocks`, frees
    gap blocks between the prefill tail and the current decode window.  This
    bounds per-request KV memory at O(prefix_len + rswa_window) instead of
    growing linearly with decode length.
    """

    @dataclass(frozen=True, kw_only=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        rswa_window: int

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert isinstance(self.manager_config.params, RSWAManager.Params)
        self.rswa_window: int = self.manager_config.params.rswa_window

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Free gap blocks that are no longer needed for attention.

        Gap = blocks entirely within
            [ceil(prefix_len / block_size) * block_size,
             max(prefix_len, processed_computed_tokens - rswa_window))

        Freed blocks are replaced with null_block in req_to_blocks so the
        block_table passed to FA4 is valid (null_block KV is all-zero;
        rswa_mask_mod marks gap positions as non-visible so FA4 skips them).
        """
        if num_prompt_tokens is None:
            super().remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            return

        bs = self.block_size
        # First block fully after the prefill boundary.
        first_gap_block = cdiv(num_prompt_tokens, bs)
        # Decode window start position; blocks before this are evictable.
        window_start = max(
            num_prompt_tokens, processed_computed_tokens - self.rswa_window
        )
        last_gap_block = window_start // bs  # exclusive upper bound
        self._remove_blocks_in_range(request_id, first_gap_block, last_gap_block)


def k31_swa_ring_tokens() -> int:
    """VLLM_K31_SWA_RING=<R> (opt-in, PD decode pools): keep every
    running request's drafter sliding-window KV in a decode-local R-token ring
    (worker side: vllm/v1/worker/gpu/k31_swa_ring.py) instead of pool blocks.
    The scheduler keeps allocating the drafter (DFlashSlidingWindowManager)
    groups' blocks as usual until a request's first step on this engine has
    completed (they are the staging blocks a P->D push / store load lands in,
    and the worker copies the window out of them before that step's forward),
    then frees them and allocates no more for the request. 0 / unset = off."""
    import os

    try:
        return max(0, int(os.environ.get("VLLM_K31_SWA_RING", "0") or 0))
    except ValueError:
        return 0


class SlidingWindowManager(SingleTypeKVCacheManager):
    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        sliding_window: int
        extra_retained_tokens: int = 0
        """The trailing edge of the window is extended by this many tokens so
        their blocks are retained (but not attended). Needed for multi-module
        spec decoding, which can re-prefill the last
        num_spec_prefill_tokens - 1 tokens from the end of the sequence and so
        must delay freeing/caching of blocks."""
        bounded_replay: bool = False
        """DeepSeek-V4.1: replay the window instead of prefix caching it."""
        rebuilt_by_replay: bool = False
        """Left out of prefix caching without a replay window of its own:
        another group's bounded replay recomputes enough tokens to rebuild it
        (e.g. the DeepSeek-V4 compressor states under the SWA replay)."""
        same_step_hits: bool = True
        """Whether a request may hit blocks that a request scheduled earlier
        in the same step fills in this step's forward. Attention can: a layer
        writes its KV in one launch and reads it in a later one. A state one
        launch both writes and reads across requests (Inkling's short-conv
        taps) cannot: such a request waits a step, as with Mamba."""

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        params = config.params
        assert isinstance(params, SlidingWindowManager.Params)
        return not (params.bounded_replay or params.rebuilt_by_replay)

    @classmethod
    def prefix_replay_tokens(cls, config: ManagerConfig) -> int:
        params = config.params
        assert isinstance(params, SlidingWindowManager.Params)
        return params.sliding_window if params.bounded_replay else 0

    @classmethod
    def sliding_window_reach(cls, config: ManagerConfig) -> int:
        params = config.params
        assert isinstance(params, SlidingWindowManager.Params)
        return params.sliding_window - 1 + params.extra_retained_tokens

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        # Per-request real-held blocks plateau at this bound because
        # `remove_skipped_blocks` runs from `allocate_slots` before each chunk's
        # `get_num_blocks_to_allocate`. During chunked prefill, we hold KV for
        # the last `sliding_window-1` computed tokens plus the in-flight tokens
        # (frees happen on the processed-token basis); never more than
        # `max_model_len`. An additional `extra_retained_tokens` trailing tokens
        # are kept alive below the window for multi-module spec decoding.
        params = config.params
        assert isinstance(params, SlidingWindowManager.Params)
        num_tokens = min(
            params.sliding_window
            - 1
            + params.extra_retained_tokens
            + max_in_flight_tokens,
            max_model_len,
        )
        # +1 because the sliding window may not start from the beginning of
        # the block. E.g. block size 4 and num_token 4 needs two blocks
        # [XXCD][EF] to store the 6-token window [CDEF].
        return cdiv(num_tokens, block_size) + 1

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        assert (
            not dcp_sharded
            or vllm_config.parallel_config.decode_context_parallel_size == 1
        ), "DCP not support sliding window."
        return super().max_allocated_blocks_per_request(
            config, block_size, dcp_sharded, vllm_config
        )

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        self.num_retained_tokens = self.sliding_window_reach(self.manager_config)
        self.same_step_hits = params.same_step_hits
        self.cached_block_ids_this_step: set[int] = set()

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        num_cached_before = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )
        if self.same_step_hits:
            return
        num_cached_after = self.num_cached_block.get(request.request_id, 0)
        if num_cached_after <= num_cached_before:
            return
        blocks = self.req_to_blocks[request.request_id]
        for block in blocks[num_cached_before:num_cached_after]:
            if not block.is_null and block.block_hash is not None:
                self.cached_block_ids_this_step.add(block.block_id)

    def defers_hit(self, new_computed_blocks: Sequence[KVCacheBlock]) -> bool:
        if not self.cached_block_ids_this_step or not new_computed_blocks:
            return False
        for block in reversed(new_computed_blocks):
            if block.is_null:
                break
            if block.block_id in self.cached_block_ids_this_step:
                return True
        return False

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
        if self.defers_hit(new_computed_blocks):
            # Backstop for direct allocate_slots callers that bypass the
            # scheduler's defers_hit check.
            return self.block_pool.num_gpu_blocks + 1
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )

    def new_step_starts(self) -> None:
        self.cached_block_ids_this_step.clear()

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
        assert isinstance(manager_config.params, SlidingWindowManager.Params), (
            "SlidingWindowManager can only be used for sliding window groups"
        )
        assert dcp_world_size == 1, "DCP not support sliding window attn now."
        # Sliding-window cache hits must stay at the group's physical block
        # granularity. resolve_block_hashes() converts finer-grained hashes to
        # that view when the hybrid-cache alignment is smaller than block_size.
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )

        # The number of contiguous blocks needed for a prefix cache hit: every
        # block the hit retains (see get_num_skipped_tokens).
        sliding_window_contiguous_blocks = cdiv(
            cls.sliding_window_reach(manager_config), block_size
        )

        # TODO: reduce i by sliding_window_contiguous_blocks when cache miss, to
        # optimize the time complexity from O(max_num_blocks) to
        # O(max_num_blocks / sliding_window_contiguous_blocks +
        # sliding_window_contiguous_blocks),
        # which is good for low cache hit rate scenarios.
        max_num_blocks = max_length // block_size
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [block_pool.null_block] * max_num_blocks
            for _ in range(len(kv_cache_group_ids))
        )
        num_contiguous_blocks = 0
        match_found = False
        # Search from right to left and early stop when a match is found.
        for i in range(max_num_blocks - 1, -1, -1):
            if cached_block := block_pool.get_cached_block(
                block_hashes[i], kv_cache_group_ids
            ):
                # Skip prefix matching check if the block is not aligned with
                # `alignment_tokens`.
                if (
                    num_contiguous_blocks == 0
                    and block_size != alignment_tokens
                    and ((i + 1) * block_size) % alignment_tokens != 0
                ):
                    continue
                # Add the cached block to the computed blocks.
                for computed, cached in zip(computed_blocks, cached_block):
                    computed[i] = cached
                num_contiguous_blocks += 1
                if num_contiguous_blocks >= sliding_window_contiguous_blocks:
                    # Trim the trailing blocks.
                    # E.g., [NULL, NULL, 8, 3, NULL, 9] -> [NULL, NULL, 8, 3]
                    # when sliding_window_contiguous_blocks=2.
                    for computed in computed_blocks:
                        del computed[i + num_contiguous_blocks :]
                    match_found = True
                    break
            else:
                num_contiguous_blocks = 0
        if not match_found:
            # The first `num_contiguous_blocks` is a cache hit even if
            # `num_contiguous_blocks < sliding_window_contiguous_blocks`.
            for computed in computed_blocks:
                del computed[num_contiguous_blocks:]
            while (
                block_size != alignment_tokens  # Faster for common case.
                and len(computed_blocks[0]) * block_size % alignment_tokens != 0
            ):
                for computed in computed_blocks:
                    computed.pop()
        hit_length = len(computed_blocks[0]) * block_size
        return computed_blocks, hit_length

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        assert isinstance(manager_config.params, SlidingWindowManager.Params)
        if alignment_tokens is None:
            # Fast path: when the coordinator imposes no alignment constraint.
            return None
        block_size = block_size * dcp_world_size
        if alignment_tokens % block_size != 0:
            # The mask is block-granular, so a sub-block alignment cannot be
            # represented exactly. This happens for hybrid offloading, where
            # ``alignment_tokens`` is the full-attention chunk size and need not
            # be a multiple of this SWA group's (DCP-scaled) block size (e.g.
            # Gemma). Fall back to dense: every block is reachable, which never
            # drops a block that could serve a hit.
            return None

        need = cdiv(cls.sliding_window_reach(manager_config), block_size)

        mask = [False] * (end_block - start_block)

        # (1) Segment-boundary tails. ``retention_interval``:
        #   None -> dense (a tail at every ``alignment_tokens`` boundary);
        #   0    -> no dense tails (only the replay boundary below);
        #   >0   -> a tail once per ``retention_interval``-sized segment.
        segment_tokens = (
            alignment_tokens
            if retention_interval is None
            else (None if retention_interval == 0 else retention_interval)
        )
        if segment_tokens is not None:
            per_segment = segment_tokens // block_size
            if need >= per_segment:
                # Every block is reachable; cache them all.
                return None
            for i in range(start_block, end_block):
                if i % per_segment >= per_segment - need:
                    mask[i - start_block] = True

            if final_segment_end_block is not None:
                final_segment_size = final_segment_end_block % per_segment
                if final_segment_size:
                    final_segment_start = final_segment_end_block - final_segment_size
                    final_tail_start = max(
                        final_segment_start, final_segment_end_block - need
                    )
                    final_tail_end = min(end_block, final_segment_end_block)
                    for i in range(max(start_block, final_tail_start), final_tail_end):
                        mask[i - start_block] = True

        # (2) Reachable-boundary tails: the replay boundary (``num_prompt - 1``,
        # capped by ``get_computed_blocks``) and any shared-prefix junction. Both
        # land before segments would cover them under sparse retention, so keep
        # the ``need``-block tail ending on each boundary explicitly.
        if retention_interval is not None:
            for boundary_tokens in reachable_boundaries:
                aligned = boundary_tokens // alignment_tokens * alignment_tokens
                end = aligned // block_size
                for j in range(max(start_block, end - need), min(end_block, end)):
                    mask[j - start_block] = True

        return mask

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """Get the number of tokens that will be skipped for attention computation.

        For sliding window, this corresponds to the tokens that are prior to
        the current sliding window.

        Example:
        sliding_window=4, num_computed_tokens=7

        Tokens:   [ 0  1  2  3  4  5  6  7 ]
                  | ---- computed -----|
                                         ^ next token to be computed
                               |-----------| sliding window for next token
                  |--skipped---|

        The current window contains tokens 4~7. Tokens 0~3 will be skipped for
        attention computation since they are outside the sliding window.
        Thus, get_num_skipped_tokens(7) == 4.

        The trailing edge of the window is extended by `extra_retained_tokens`
        so that those extra trailing tokens' blocks are retained (but not
        attended). This is needed for multi-module spec decoding which can
        re-prefill the last num_spec_prefill_tokens - 1 tokens from the end
        of the sequence, and thus needs to delay freeing/caching of blocks.

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.

        """
        return max(0, num_computed_tokens - self.num_retained_tokens)


class _TailBackedSlidingWindowManager(SlidingWindowManager):
    """Sliding-window manager whose writers skip null block 0 and back step tails."""

    @dataclass(frozen=True, slots=True)
    class Params(SlidingWindowManager.Params):
        num_speculative_tokens: int = 0
        """Drafts each step verifies; `T` counts them before acceptance."""
        max_in_flight_steps: int = 1
        num_lookahead_tokens: int = 0
        """Slots each allocation backs past its target tokens for the drafts."""

        @property
        def tail_tokens(self) -> int:
            """Tokens below `T` a subsequent step can still read: the window,
            plus the drafts each in-flight step counts in `T` and may reject."""
            return (
                self.sliding_window
                + self.extra_retained_tokens
                + self.num_speculative_tokens * self.max_in_flight_steps
            )

    @classmethod
    def _max_boundary_blocks(cls, params: Params, block_size: int) -> int:
        return 0

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        # The processed prefix's window plus one tail per in-flight step: steps
        # back only their own trailing tail, however long their chunk. Both
        # bounds cover the lookahead slots past the last allocation's tokens.
        params = config.params
        assert isinstance(params, _TailBackedSlidingWindowManager.Params)
        window_blocks = super().max_admission_blocks(
            config,
            block_size,
            max_in_flight_tokens + params.num_lookahead_tokens,
            max_model_len,
        )
        assert window_blocks is not None
        tail_blocks = (
            cdiv(params.tail_tokens + params.num_lookahead_tokens, block_size) + 1
        )
        sparse_blocks = (params.max_in_flight_steps + 1) * tail_blocks + (
            cls._max_boundary_blocks(params, block_size)
        )
        return min(window_blocks, sparse_blocks)

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, _TailBackedSlidingWindowManager.Params)
        self.tail_tokens = params.tail_tokens
        # req_id -> length of the block-table prefix known to be all null.
        self._num_null_prefix_blocks: dict[str, int] = {}

    def _remove_blocks_in_range(
        self,
        request_id: str,
        first_block: int,
        last_block: int,
    ) -> None:
        # Earlier chunks' tails sit above null runs, so unlike the base scan
        # this one cannot stop at the first null block.
        assert first_block == 0
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return
        last_block = min(last_block, len(blocks))
        start = self._num_null_prefix_blocks.get(request_id, 0)
        freed: list[KVCacheBlock] = []
        for i in range(last_block - 1, start - 1, -1):
            if not blocks[i].is_null:
                freed.append(blocks[i])
                blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)
        self._num_null_prefix_blocks[request_id] = max(start, last_block)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._num_null_prefix_blocks.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
        # The request span bounds short prompts; in-flight tails bound long ones.
        assert self.max_admission_blocks_per_request is not None
        blocks = self.req_to_blocks.get(request_id, ())
        start = self._num_null_prefix_blocks.get(request_id, 0)
        num_held_blocks = sum(not blocks[i].is_null for i in range(start, len(blocks)))
        num_required_blocks = min(
            cdiv(num_tokens, self.block_size), self.max_admission_blocks_per_request
        )
        return max(num_required_blocks - num_held_blocks, 0)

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
        if self.defers_hit(new_computed_blocks):
            return self.block_pool.num_gpu_blocks + 1
        if apply_admission_cap:
            return self.get_num_blocks_to_reserve(request_id, num_tokens)
        return super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            prefill_end=prefill_end,
        )


class SparseSlidingWindowManager(_TailBackedSlidingWindowManager):
    """Back step tails and reachable prefix-cache tails with physical blocks.

    Writers must skip block zero (null_block) and read intra-step history from
    activations.
    """

    @classmethod
    def _max_boundary_blocks(
        cls, params: _TailBackedSlidingWindowManager.Params, block_size: int
    ) -> int:
        # Resend, extension, and shared-prefix boundaries.
        num_retained_tokens = params.sliding_window - 1 + params.extra_retained_tokens
        return 3 * cdiv(num_retained_tokens, block_size)

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert not self.enable_caching or self.retention_interval == 0

    def _allocation_mask(
        self,
        start: int,
        end: int,
        num_tokens_main_model: int,
        reachable_boundaries: Sequence[int],
    ) -> list[bool]:
        if start >= end:
            return []
        # A KV connector can return a hit even with local prefix caching off.
        assert len(reachable_boundaries) <= 3
        mask = self.reachable_block_mask(
            start,
            end,
            self.cache_hit_alignment_tokens,
            self.group_block_size,
            self.manager_config,
            retention_interval=0,
            reachable_boundaries=reachable_boundaries,
        )
        assert mask is not None
        tail = max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size
        mask[max(tail - start, 0) :] = [True] * max(end - max(tail, start), 0)
        return mask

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
        *,
        reachable_boundaries: Sequence[int] = (),
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        if apply_admission_cap or self.defers_hit(new_computed_blocks):
            return num_blocks
        start = max(
            len(self.req_to_blocks.get(request_id, ())) + len(new_computed_blocks),
            cdiv(total_computed_tokens, self.block_size),
        )
        return num_blocks - self._allocation_mask(
            start,
            cdiv(num_tokens, self.block_size),
            num_tokens_main_model,
            reachable_boundaries,
        ).count(False)

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        *,
        reachable_boundaries: Sequence[int] = (),
    ) -> list[KVCacheBlock]:
        assert request_id not in self._partial_hit_reqs
        blocks = self.req_to_blocks[request_id]
        mask = self._allocation_mask(
            len(blocks),
            cdiv(num_tokens, self.block_size),
            num_tokens_main_model,
            reachable_boundaries,
        )
        allocated = self.block_pool.get_new_blocks(sum(mask))
        new_blocks = iter(allocated)
        entries = [next(new_blocks) if backed else self._null_block for backed in mask]
        blocks.extend(entries)
        if self._record_new_block_ids:
            self.new_block_ids.extend(block.block_id for block in allocated)
        return entries


class DFlashSlidingWindowManager(_TailBackedSlidingWindowManager):
    """Regular-attention sliding-window drafter KV read only near the end.

    A prefix hit at `h` for a request of `L` tokens needs cached blocks only in
    `[L - sliding_window + 1, h)`: the drafter reads only past the last target
    token, and everything from `h` on is recomputed.

    With a prefix-match unit finer than the block, a hit may end inside a
    block in two ways:

    - At or below `L - sliding_window + 1` it needs no drafter KV. The block
      it ends in is backed fresh rather than copied: its tokens below `h` are
      never written, and no draft reads them. It is left out of the prefix
      cache, since its block hash would claim them, as are blocks a
      KV-connector load allocated but may not have filled.
    - At a cached prompt-tail entry, which the hit copies, as full attention
      does. Each request registers its prompt's tail, so the next turn hits
      there even when it adds fewer tokens than the window.
    """

    supports_fine_grained_hash_lookup: ClassVar[bool] = True
    leaves_partial_hit_head_unwritten: ClassVar[bool] = True

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        # req_id -> end of the blocks holding the request's prefix hit, local
        # and external, until `cache_blocks` passes it. Blocks the hit did not
        # take from this cache may hold tokens the request never wrote.
        self._hit_end_block: dict[str, int] = {}
        # VLLM_K31_SWA_RING (opt-in, PD decode pools): the drafter's
        # window of a running request lives in the worker's ring
        # (vllm/v1/worker/gpu/k31_swa_ring.py) once its first step on this
        # engine has completed; its pool blocks are then only staging blocks.
        self.k31_ring = k31_swa_ring_tokens() > 0
        # Requests whose window lives in the ring (no pool blocks).
        self._k31_ring_engaged: set[str] = set()

    # ------------------------------------------------- VLLM_K31_SWA_RING
    def k31_ring_release(self, request_id: str) -> int:
        """Free the request's staging blocks once its first step has completed
        (the worker copied the window into the ring before that step's forward)
        and stop allocating for it. Idempotent; returns the blocks freed."""
        if not self.k31_ring or request_id in self._k31_ring_engaged:
            return 0
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return 0
        null = self._null_block
        freed = [b for b in reversed(blocks) if not b.is_null]
        blocks[:] = [null] * len(blocks)
        self.num_cached_block[request_id] = len(blocks)
        self._num_null_prefix_blocks[request_id] = len(blocks)
        self._hit_end_block.pop(request_id, None)
        self._partial_hit_reqs.pop(request_id, None)
        self._k31_ring_engaged.add(request_id)
        if freed:
            self.block_pool.free_blocks(freed)
        return len(freed)

    def _k31_in_ring(self, request_id: str) -> bool:
        return self.k31_ring and request_id in self._k31_ring_engaged

    def get_num_blocks_to_allocate(self, request_id: str, *args, **kwargs) -> int:
        if self._k31_in_ring(request_id):
            return 0
        return super().get_num_blocks_to_allocate(request_id, *args, **kwargs)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        if self._k31_in_ring(request_id):
            # Keep the table positional (null-padded) so length-based logic
            # holds; the worker addresses this request's window by its ring row.
            req_blocks = self.req_to_blocks[request_id]
            need = cdiv(num_tokens, self.block_size) - len(req_blocks)
            if need > 0:
                req_blocks.extend([self._null_block] * need)
                self.num_cached_block[request_id] = len(req_blocks)
                self._num_null_prefix_blocks[request_id] = len(req_blocks)
            return []
        return super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if self._k31_in_ring(request_id):
            return
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
        if self._k31_in_ring(request_id):
            return 0
        return super().get_num_blocks_to_reserve(request_id, num_tokens)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._hit_end_block.pop(request_id, None)
        self._k31_ring_engaged.discard(request_id)
        return super().pop_blocks_for_free(request_id)

    def _has_partial_local_hit(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
    ) -> bool:
        # A hit on a prompt-tail entry copies that block. A hit below the
        # window omits the block it ends in, which the next allocation backs
        # fresh instead.
        return (
            super()._has_partial_local_hit(
                new_computed_blocks, num_local_computed_tokens
            )
            and not new_computed_blocks[-1].is_null
        )

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if self._k31_in_ring(request.request_id):
            return
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )
        # The next turn hits this prompt's end even when it adds fewer tokens
        # than the window. Tokens below this request's hit may be unwritten,
        # but its hit lies at or below `num_prompt_tokens - sliding_window + 1`,
        # and `find_longest_cache_hit` takes the entry only for requests longer
        # than the prompt. A request resumed past its prompt was hit against a
        # longer length, so it registers no tail.
        if (
            self.block_size != self.block_pool.hash_block_size
            and request.num_output_tokens == 0
        ):
            self._cache_prompt_tail_block(request, num_tokens)

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        hit_end_block = cdiv(
            num_local_computed_tokens + num_external_computed_tokens, self.block_size
        )
        if hit_end_block > self.num_cached_block[request_id]:
            self._hit_end_block[request_id] = hit_end_block

    def _refine_block_mask(
        self,
        request: Request,
        start_block: int,
        end_block: int,
        block_mask: list[bool] | None,
    ) -> list[bool] | None:
        # Cache only blocks the request wrote in full: the block a sub-block
        # hit ends in is backed fresh, and a KV-connector load fills only the
        # blocks a draft reads.
        hit_end_block = self._hit_end_block.get(request.request_id)
        if hit_end_block is None:
            return block_mask
        if hit_end_block <= end_block:
            del self._hit_end_block[request.request_id]
        if hit_end_block <= start_block:
            return block_mask
        block_mask = (
            [True] * (end_block - start_block) if block_mask is None else block_mask
        )
        for i in range(min(hit_end_block, end_block) - start_block):
            block_mask[i] = False
        return block_mask

    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:
        # Draft steps read only from the tail below the target tokens.
        return max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size

    @classmethod
    def hit_start_block(
        cls, config: ManagerConfig, num_request_tokens: int, block_size: int
    ) -> int:
        # The first draft reads only the window before the request's end.
        return (
            max(num_request_tokens - cls.sliding_window_reach(config), 0) // block_size
        )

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
        """Longest hit whose blocks in `[L - sliding_window + 1, hit)` are cached.

        `num_request_tokens` (`L`) defaults to `max_length`, which asks
        for the tail before the hit itself, like plain sliding window.
        Underestimating `L` only asks for more blocks than needed.

        With `alignment_tokens` below `block_size`, a hit may end inside a
        block: below the window, where the returned blocks stop before that
        block, or at a cached prompt-tail entry, the last block returned.
        """
        assert isinstance(manager_config.params, DFlashSlidingWindowManager.Params)
        assert dcp_world_size == 1
        # Prompt-tail entries are keyed at hash units; the run at whole blocks.
        unit_block_hashes = block_hashes
        block_hashes = resolve_block_hashes(
            block_hashes, block_pool.hash_block_size, block_size
        )
        if num_request_tokens is None:
            num_request_tokens = max_length
        max_num_blocks = max_length // block_size
        num_retained_tokens = cls.sliding_window_reach(manager_config)
        first_read = max(num_request_tokens - num_retained_tokens, 0)
        first_block = cls.hit_start_block(
            manager_config, num_request_tokens, block_size
        )
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [block_pool.null_block] * max_num_blocks for _ in kv_cache_group_ids
        )
        num_blocks = min(first_block, max_num_blocks)
        while num_blocks < max_num_blocks and (
            cached_block := block_pool.get_cached_block(
                block_hashes[num_blocks], kv_cache_group_ids
            )
        ):
            for computed, cached in zip(computed_blocks, cached_block):
                computed[num_blocks] = cached
            num_blocks += 1
        if alignment_tokens < block_size:
            assert block_size % alignment_tokens == 0
            assert alignment_tokens == block_pool.hash_block_size
            for computed in computed_blocks:
                del computed[num_blocks:]
            # A hit up to the window's first read needs no drafter KV. When it
            # is longer than the cached run, the run had no blocks: the run
            # starts at `first_block`, which holds `first_read`.
            hit_length = max(
                num_blocks * block_size,
                min(max_length, first_read) // alignment_tokens * alignment_tokens,
            )
            # A prompt-tail entry in the block after the run extends the run
            # into that block, which the hit copies (as full attention does).
            # Probe high-to-low; only an entry past `hit_length` helps.
            assert isinstance(unit_block_hashes, Sequence), (
                "fine-grained lookup needs the hash-unit block hashes"
            )
            scale_factor = block_size // alignment_tokens
            first_unit = num_blocks * scale_factor
            end_unit = min(
                first_unit + scale_factor - 1,
                max_length // alignment_tokens,
                len(unit_block_hashes),
            )
            # An entry at `b` belongs to a prompt of at most `b` plus this many
            # tokens. Its writer's hit lies below that prompt's window, so a
            # request at least as long never reads tokens the writer left
            # unwritten.
            min_reader_tokens = (
                alignment_tokens - 1 + max(1, block_pool.num_hash_lookahead_tokens)
            )
            for unit in range(end_unit - 1, first_unit - 1, -1):
                tail_tokens = (unit + 1) * alignment_tokens
                if tail_tokens <= hit_length:
                    break
                if num_request_tokens < tail_tokens + min_reader_tokens:
                    continue
                cached_tail = block_pool.get_cached_block(
                    unit_block_hashes[unit], kv_cache_group_ids
                )
                if cached_tail:
                    for computed, cached in zip(computed_blocks, cached_tail):
                        computed.append(cached)
                    return computed_blocks, (unit + 1) * alignment_tokens
            for computed in computed_blocks:
                del computed[hit_length // block_size :]
            return computed_blocks, hit_length
        assert alignment_tokens % block_size == 0
        num_blocks = (
            num_blocks
            * block_size
            // alignment_tokens
            * (alignment_tokens // block_size)
        )
        for computed in computed_blocks:
            del computed[num_blocks:]
        return computed_blocks, num_blocks * block_size

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        if retention_interval is None or alignment_tokens is None:
            # Dense: only tails are ever backed, so this caches all of them.
            return None
        # A hit at a boundary `b` for a request ending at `b + 1` reads the
        # blocks in `[b + 2 - sliding_window, b)`; a longer request reads
        # fewer. Any other position, segment boundaries included, needs drafter
        # KV only for a request ending within the window past it, so sparse
        # retention keeps just the boundary tails.
        num_retained_tokens = cls.sliding_window_reach(manager_config)
        mask = [False] * (end_block - start_block)
        for boundary_tokens in reachable_boundaries:
            hit_tokens = boundary_tokens // alignment_tokens * alignment_tokens
            first_read = max(boundary_tokens + 1 - num_retained_tokens, 0)
            for j in range(
                max(start_block, first_read // block_size),
                min(end_block, hit_tokens // block_size),
            ):
                mask[j - start_block] = True
        return mask


class CircularBufferManager(SingleTypeKVCacheManager):
    """Claims the ring's single block per request; prefix caching disabled.

    `block_size` is the ring capacity. It must exceed the compression ratio
    by the speculative lookahead: a speculative step stores all of its rows,
    drafts included, before acceptance is known, while the next step still
    reads the open group's committed keys from the ring.
    """

    zeroes_new_blocks: ClassVar[bool] = False

    uses_slot_mapping: ClassVar[bool] = False
    block_table_token_alignment: ClassVar[int | None] = None

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        return False

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        # The ring occupies one block per request for its whole lifetime.
        return 1

    @classmethod
    def max_num_blocks_per_req(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
        max_len: int,
    ) -> int:
        return 1

    def _claim_ring_block(
        self, request_id: str, record_for_zeroing: bool = True
    ) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        if req_blocks:
            return []
        new_blocks = self.block_pool.get_new_blocks(1)
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids and record_for_zeroing:
            self.new_block_ids.extend(block.block_id for block in new_blocks)
        return new_blocks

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
        return 0 if self.req_to_blocks.get(request_id) else 1

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        return self._claim_ring_block(request_id)

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        self._claim_ring_block(request_id, record_for_zeroing)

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
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        return

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        return

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0


class ChunkedLocalAttentionManager(SingleTypeKVCacheManager):
    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        attention_chunk_size: int

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        # During chunked prefill, we hold KV for at most one chunk window plus
        # the in-flight tokens, since frees happen on the processed-token basis.
        assert isinstance(config.params, ChunkedLocalAttentionManager.Params)
        num_tokens = min(
            config.params.attention_chunk_size + max_in_flight_tokens, max_model_len
        )
        return cdiv(num_tokens, block_size)

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert isinstance(
            self.manager_config.params, ChunkedLocalAttentionManager.Params
        )
        self.attention_chunk_size = self.manager_config.params.attention_chunk_size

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
        """For chunked local attention, we need to find the longest cache hit
        prefix of the blocks that is not longer than `max_length`. The prefix
        should be a common prefix hit for all the kv cache groups in
        `kv_cache_group_ids`. If no cache hit is found, return an empty list.
        note we mark as computed if the whole block is outside of the local
        window, and set the block as null. Examples:

        1. Attention chunk size of 8, block size of 4, max length of 15
        for next token at 15th (zero-indexed), 8th - 14th tokens are in
        the window(needs lookup), 0th - 7th are not in the window,
        so they are already marked as computed. We check the complete
        block3 (8th - 11th tokens), Assume block 3 is hit, we will return
        [null, null, block 3], otherwise, we return [null, null]

        2. Attention chunk size of 8, block size of 4, max length of 16
        for next token at 16th (zero-indexed), 0th - 15th tokens are not
        in the window, so they are already marked as computed.
        we return 4 blocks[null, null, null, null]

        Args:
            block_hashes: The block hashes of the request.
            max_length: The maximum length of the cache hit prefix.
            kv_cache_group_ids: The ids of the kv cache groups.
            block_pool: The block pool.
            block_size: The groups' block size.
            manager_config: The groups' manager config.
            dcp_world_size: The world size of decode context parallelism.
            alignment_tokens: The returned cache hit length (in tokens) should
                be a multiple of this value (in tokens).
            num_request_tokens: Unused; see the base class.

        Returns:
            A list of cached blocks

        """
        params = manager_config.params
        assert isinstance(params, ChunkedLocalAttentionManager.Params), (
            "ChunkedLocalAttentionManager can only be used for "
            "chunked local attention groups"
        )
        assert dcp_world_size == 1, "DCP not support chunked local attn now."
        assert block_size == alignment_tokens, (
            "KV cache groups with different block sizes are not compatible with "
            "chunked local attention now"
        )
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )
        max_num_blocks = max_length // block_size
        if max_length > 0:
            local_attention_start_idx = (
                max_length // params.attention_chunk_size * params.attention_chunk_size
            )
        else:
            local_attention_start_idx = 0
        # we marked blocks out of window as computed
        # with null blocks, and blocks inside window based on cache lookup
        # result [null] [null] ... [null] [hit block 1 (1st block contain
        # last window)] [hit block 2] ... [hit block x]
        local_attention_start_block_idx = local_attention_start_idx // block_size
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [block_pool.null_block] * local_attention_start_block_idx
            for _ in range(len(kv_cache_group_ids))
        )
        for i in range(local_attention_start_block_idx, max_num_blocks):
            block_hash = block_hashes[i]
            if cached_block := block_pool.get_cached_block(
                block_hash, kv_cache_group_ids
            ):
                for computed, cached in zip(computed_blocks, cached_block):
                    computed.append(cached)
            else:
                break
        hit_length = len(computed_blocks[0]) * block_size
        return computed_blocks, hit_length

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """Get the number of tokens that will be skipped for attention computation.

        For chunked local attention, this corresponds to the tokens that are on
        the left side of the current chunk.

        Example 1:
        chunk size = 8, num_computed_tokens = 13
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 | ----- computed ---------------|
                                                  ^^ next token to be computed
                                   |----------------| <-- attention window for
                                                          next token
                 |--- skipped -----|
        Output: get_num_skipped_tokens(13) == 8

        Example 2:
        chunk size = 8, num_computed_tokens = 8
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 | --- computed ---|
                                     ^ next token to be computed
                                   |--| <-- attention window for next token
                 | --- skipped ----|
        Output: get_num_skipped_tokens(8) == 8

        Example 3:
        chunk size = 8, num_computed_tokens = 7
        Tokens:  [ 0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15 ] ...
                 |---computed---|
                                 ^ next token to be computed
                 |-----------------| <-- attention window for next token
                 no token should be skipped.
        Output: get_num_skipped_tokens(7) == 0

        Args:
            num_computed_tokens: The number of tokens that have been computed.

        Returns:
            The number of tokens that will be skipped for attention computation.

        """
        num_skipped_tokens = (
            num_computed_tokens // self.attention_chunk_size
        ) * self.attention_chunk_size
        return num_skipped_tokens


class MambaManager(SingleTypeKVCacheManager):
    """KV cache manager for Mamba / linear-attention recurrent state blocks.

    Block-slot invariant (`prefix_caching=True`):
        `req_to_blocks[i]` strictly belongs to token range `(i * B, (i + 1) * B]`.
        Interior prefill checkpoints are exported to detached blocks outside
        `req_to_blocks` so `req_to_blocks[i]` never aliases another block's state.
    """

    supports_fine_grained_hash_lookup: ClassVar[bool] = True
    zeroes_new_blocks: ClassVar[bool] = False

    @property
    def has_positionally_stable_blocks(self) -> bool:
        # With prefix caching, Mamba can null interior states and relocate
        # speculative blocks in place. Without it, blocks keep their positions.
        return not self.prefix_caching

    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        enable_prefix_caching: bool = False
        num_speculative_blocks: int = 0
        num_prefill_checkpoint_blocks: int = 0
        prefill_checkpoint_alignment: int | None = None
        prefill_chunk_alignment: int = 1

    block_table_token_alignment: ClassVar[int | None] = None

    @classmethod
    def can_share_block_table(cls, specs: Sequence[KVCacheSpec]) -> bool:
        mamba_specs = [spec for spec in specs if isinstance(spec, MambaSpec)]
        assert len(mamba_specs) == len(specs)
        # Each state block holds one state, so every layer's page must match.
        return (
            len({spec.page_size_bytes for spec in mamba_specs}) == 1
            and len({spec.tp_replicated for spec in mamba_specs}) == 1
        )

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        params = config.params
        assert isinstance(params, MambaManager.Params)
        if params.enable_prefix_caching:
            # Sparse retention holds the decode state at the last boundary of the
            # common block grid (LCM of all groups' block sizes) so a follow-up
            # turn can resume from it. When that grid is coarser than the Mamba
            # block, the held state lags behind the running state and needs a
            # third block next to the usual two (previous state copied from, and
            # current state). Mamba and attention blocks normally have the same
            # token size, so in practice this happens only with DCP > 1, where
            # attention blocks are DCP times larger, or when the Mamba block was
            # lowered below the attention block.
            dcp_size = vllm_config.parallel_config.decode_context_parallel_size
            attn_block_size = vllm_config.cache_config.block_size or block_size
            decode_hold = int(
                vllm_config.cache_config.prefix_cache_retention_interval == 0
                and attn_block_size * dcp_size > block_size
            )
            return (
                2
                + decode_hold
                + params.num_speculative_blocks
                + params.num_prefill_checkpoint_blocks
            )
        return 1 + params.num_speculative_blocks

    @classmethod
    def max_num_blocks_per_req(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
        max_len: int,
    ) -> int:
        # Mamba state is replicated across DCP/PCP ranks, never sharded, so
        # no CP scaling applies.
        params = config.params
        assert isinstance(params, MambaManager.Params)
        if params.enable_prefix_caching:
            # Block table rows are position-indexed over the full sequence
            # even though only 2 + num_speculative_blocks state blocks are
            # resident at a time (earlier states are nulled out by
            # remove_skipped_blocks), so the row length must cover max_len
            # rather than max_allocated_blocks_per_request.
            return cdiv(max_len, block_size) + params.num_speculative_blocks
        return cls.max_allocated_blocks_per_request(
            config, block_size, dcp_sharded, vllm_config
        )

    def __init__(
        self, kv_cache_group: KVCacheGroup, block_pool: BlockPool, **kwargs
    ) -> None:
        super().__init__(kv_cache_group, block_pool, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, MambaManager.Params)
        assert params.enable_prefix_caching or not self.enable_caching, (
            "Mamba prefix caching requires a group built with prefix caching"
        )
        self.prefix_caching = params.enable_prefix_caching
        self.num_speculative_blocks: int = params.num_speculative_blocks
        self.prefill_checkpoint_alignment = params.prefill_checkpoint_alignment
        self.has_prefill_checkpoint_blocks = (
            self.enable_caching and params.num_prefill_checkpoint_blocks > 0
        )
        # Sparse retention caches the latest decode state when freed.
        self.keep_decode_resume_state = (
            self.enable_caching and self.retention_interval == 0
        )
        self._pending_prefill_checkpoints: dict[str, tuple[int, KVCacheBlock]] = {}
        # K31_R2D_KFREE: running requests whose state lives
        # in the worker's R2d node regions (blocks released; nothing allocated or
        # cached for them until they are freed / preempted).
        self._k31_kfree_released: set[str] = set()
        if self.prefix_caching:
            # Mapping from request ID to the index of the block
            # allocated in the previous step
            self.last_state_block_idx: dict[str, int] = {}
            self._num_retired_blocks: dict[str, int] = {}
            self._decode_resume_blocks: dict[str, int] = {}
            # The set of the requests that have been allocated blocks
            self._allocated_block_reqs: set[str] = set()
            # Block indices left holding a mid-block input state when a prefill
            # chunk started inside that block and crossed its boundary.
            self._mid_block_states: dict[str, set[int]] = {}
            # Requests that registered their own last-prompt-boundary partial
            # tail (producers). A later CoW hands its private copy to the
            # connector; a request that finishes first hands off this table
            # source directly.
            self._producer_partial_tail_reqs: dict[str, tuple[KVCacheBlock, int]] = {}
            # Tracks Mamba tip chains (None = root tip, BlockHash = t-1
            # fallback, _FALLBACK_TIP = already extended once). Shared
            # junctions and fork points are popped to stay in normal LRU.
            self._tips: dict[BlockHash, BlockHash | None] = {}
            self._req_hit: dict[str, BlockHash] = {}
            self._req_tip: dict[str, tuple[int, BlockHash]] = {}

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        super().add_local_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        if (
            self.enable_caching
            and new_computed_blocks
            and new_computed_blocks[-1].block_hash is not None
        ):
            self._req_hit[request_id] = get_block_hash(
                new_computed_blocks[-1].block_hash
            )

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
        assert dcp_world_size == 1, "DCP not support mamba now."
        block_hashes = resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )
        computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(len(kv_cache_group_ids))
        )
        hit_length = 0
        if alignment_tokens < block_size and block_size % alignment_tokens == 0:
            # list or lazy BlobBlockHashes view
            assert isinstance(block_hashes, Sequence)
            hash_block_size = alignment_tokens
            scale_factor = block_size // hash_block_size
            max_num_partial_units = min(
                max_length // hash_block_size, len(block_hashes)
            )
            for fine_idx in range(max_num_partial_units - 1, -1, -1):
                num_tokens = (fine_idx + 1) * hash_block_size
                block_hash = block_hashes[fine_idx]
                if cached_block := block_pool.get_cached_block(
                    block_hash, kv_cache_group_ids
                ):
                    block_idx = fine_idx // scale_factor
                    for computed, cached in zip(computed_blocks, cached_block):
                        computed.extend([block_pool.null_block] * block_idx)
                        computed.append(cached)
                    hit_length = num_tokens
                    break
            return computed_blocks, hit_length

        max_num_blocks = max_length // block_size
        # Search from right to left and early stop when a match is found.
        for i in range(max_num_blocks - 1, -1, -1):
            if cached_block := block_pool.get_cached_block(
                block_hashes[i], kv_cache_group_ids
            ):
                # When enable Mamba prefix caching, `block_size` will be aligned
                # across full attention layers and Mamba layers to ensure the
                # prefix hit length aligned at block
                if (
                    block_size != alignment_tokens  # Faster for common case.
                    and (i + 1) * block_size % alignment_tokens != 0
                ):
                    continue
                for computed, cached in zip(computed_blocks, cached_block):
                    # the hit length logic later assumes:
                    #  hit_length = len(hit_blocks_other_attn[0])
                    #               * self.other_block_size
                    # so we insert dummy blocks at the beginning:
                    computed.extend([block_pool.null_block] * i)
                    computed.append(cached)
                hit_length = (i + 1) * block_size
                break  # we just need the last match - early stopping

        return computed_blocks, hit_length

    @classmethod
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        """Sparse Mamba state-snapshot retention.

        `retention_interval`:

          `None` -> dense (cache every block)
          `0`    -> keep only the `reachable_boundaries` states (default)

        `reachable_boundaries` are proven reuse points (the replay boundary and
        any cross-request shared-prefix junction, Marconi-style APC); their
        boundary state is always kept so sparse retention does not defeat reuse.
        Decode states are handled by `cache_blocks_on_free` instead.
        """
        if retention_interval not in (0, None):
            raise ValueError(
                f"prefix_cache_retention_interval ({retention_interval}) "
                "must be 0 or None for Mamba KV cache groups."
            )
        if retention_interval is None or alignment_tokens is None:
            # Dense caching or no alignment constraint imposed.
            return None
        mask = [False] * (end_block - start_block)

        # Keep the single state block ending on each reachable boundary (the
        # replay boundary and any shared-prefix junction).
        for boundary_tokens in reachable_boundaries:
            aligned = boundary_tokens // alignment_tokens * alignment_tokens
            boundary_block = aligned // block_size - 1
            if start_block <= boundary_block < end_block:
                mask[boundary_block - start_block] = True

        return mask

    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        if not self.prefix_caching:
            return super()._remove_blocks_in_range(request_id, first_block, last_block)
        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        freed: list[KVCacheBlock] = []
        resume_idx = self._decode_resume_blocks.get(request_id)
        # Mamba prefill leaves null gaps between states awaiting retirement.
        for i in range(last_block - 1, first_block - 1, -1):
            if i == resume_idx or blocks[i].is_null:
                continue
            freed.append(blocks[i])
            blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)
        # Keep a held pin inside the range so it is retired once superseded.
        self._num_retired_blocks[request_id] = (
            resume_idx
            if resume_idx is not None and first_block <= resume_idx < last_block
            else last_block
        )

    def k31_kfree_release(self, request_id: str) -> list[KVCacheBlock]:
        """K31_R2D_KFREE: the request's state moved into the worker's R2d node
        regions in a completed step; null its blocks and hand them back (the
        caller frees them, fenced on the in-flight step) and stop allocating,
        checkpointing and caching for it. Idempotent."""
        if request_id in self._k31_kfree_released:
            return []
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return []
        null = self._null_block
        # Allocation order, like pop_blocks_for_free (callers free reversed).
        freed = [b for b in blocks if b is not null and not b.is_null]
        blocks[:] = [null] * len(blocks)
        self._k31_kfree_released.add(request_id)
        self._partial_hit_reqs.pop(request_id, None)
        if self.prefix_caching:
            self.last_state_block_idx.pop(request_id, None)
            self._num_retired_blocks.pop(request_id, None)
            self._decode_resume_blocks.pop(request_id, None)
            self._mid_block_states.pop(request_id, None)
            self._producer_partial_tail_reqs.pop(request_id, None)
            self._pending_boundary_state_offloads = [
                entry
                for entry in self._pending_boundary_state_offloads
                if entry[0] != request_id
            ]
        return freed

    def k31_kfree_is_released(self, request_id: str) -> bool:
        return request_id in self._k31_kfree_released

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if request_id in self._k31_kfree_released:  # K31_R2D_KFREE
            return
        if self.keep_decode_resume_state and num_prompt_tokens is not None:
            resume_idx = self._decode_resume_block_idx(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            blocks = self.req_to_blocks.get(request_id, [])
            if (
                resume_idx is not None
                and resume_idx < len(blocks)
                and not blocks[resume_idx].is_null
            ):
                # Hold one common-boundary state; `_remove_blocks_in_range`
                # retires the previous one and the states in between.
                self._decode_resume_blocks[request_id] = resume_idx
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )
        if self.prefix_caching:
            # `last_state_block_idx` refers to the block index allocated two steps ago.
            # The block allocated in the previous step is used to copy Mamba states
            # into the block allocated in the current step; the earlier block is
            # no longer needed and should be freed here.
            last_state_block_idx = self.last_state_block_idx.get(request_id)
            # Blocks allocated during prefill may be non-contiguous. Use
            # `last_state_block_idx` to free the appropriate block and replace it
            # with a null block.
            if (
                last_state_block_idx is not None
                and last_state_block_idx != self._decode_resume_blocks.get(request_id)
                and last_state_block_idx
                < cdiv(processed_computed_tokens, self.block_size) - 1
            ):
                blocks = self.req_to_blocks[request_id]
                if blocks[last_state_block_idx] != self._null_block:
                    self.block_pool.free_blocks([blocks[last_state_block_idx]])
                    blocks[last_state_block_idx] = self._null_block

    @staticmethod
    def _is_prefill_chunk(
        query_start: int,
        query_end: int,
        prefill_end: int,
        num_prompt_tokens: int | None,
    ) -> bool:
        """Multi-token prefill chunk (excludes decode, spec verify, and a
        1-token prompt tail padded with placeholder drafts)."""
        return (
            query_end > query_start + 1
            and (prefill_end <= 0 or query_start < prefill_end)
            and not (
                num_prompt_tokens is not None
                and query_start + 1 == num_prompt_tokens == prefill_end
            )
        )

    def _select_prefill_checkpoint(
        self,
        query_start: int,
        query_end: int,
        prefill_end: int,
        num_prompt_tokens: int | None,
        retention_interval: int | None,
    ) -> int:
        assert retention_interval in (0, None)
        if not self.has_prefill_checkpoint_blocks or not self._is_prefill_chunk(
            query_start, query_end, prefill_end, num_prompt_tokens
        ):
            return 0
        lookahead = self.block_pool.num_hash_lookahead_tokens
        candidates = [
            get_reusable_prefix_length(
                num_prompt_tokens if num_prompt_tokens is not None else query_end,
                lookahead,
                self.cache_hit_alignment_tokens,
            )
        ]
        if retention_interval is None:
            candidates.append(
                get_reusable_prefix_length(query_end, lookahead, self.block_size)
            )
        return max(
            (
                pos
                for pos in candidates
                if is_mamba_prefill_checkpoint_valid(
                    query_start,
                    query_end,
                    pos,
                    self.block_pool.hash_block_size,
                    self.prefill_checkpoint_alignment,
                )
            ),
            default=0,
        )

    def has_unmaterialized_hit(
        self,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
    ) -> bool:
        # Mamba reads its initial state before other requests in the same step
        # write theirs, so neither full nor partial hits can consume a block
        # cached in the current step.
        return bool(new_computed_blocks) and self.block_pool.is_block_unmaterialized(
            new_computed_blocks[-1]
        )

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
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> int:
        if request_id in self._k31_kfree_released:  # K31_R2D_KFREE
            return 0
        if not self.prefix_caching:
            # Allocate extra `num_speculative_blocks` blocks for
            # speculative decoding (MTP/EAGLE) with linear attention.
            if self.num_speculative_blocks > 0:
                num_tokens += self.group_block_size * self.num_speculative_blocks
            return super().get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
            )
        else:
            # We don't allocate blocks for lookahead tokens with prefix caching: if
            # x * block_size tokens are scheduled, num_tokens is
            # x * block_size + num_lookahead_tokens and breaks the alignment.
            # We can ignore lookahead tokens because current draft models don't have
            # mamba layers.
            num_tokens = num_tokens_main_model

            # NOTE(tdouble): this is an over-estimate of how many blocks we need because
            # num_tokens can include draft tokens that will later be rejected.
            num_required_blocks = (
                cdiv(num_tokens, self.block_size) + self.num_speculative_blocks
            )
            blocks_allocated = request_id in self._allocated_block_reqs
            req_blocks = self.req_to_blocks[request_id]
            num_hit_blocks = len(new_computed_blocks) + len(req_blocks)
            num_external_blocks = 0
            if total_computed_tokens > num_local_computed_tokens and not req_blocks:
                # Adopting an external hit: blocks before its last state are
                # nulled, and the block holding that state is taken on top of
                # the chunk's own blocks, so it stays outside the per-step cap.
                num_skipped_blocks = (
                    self.get_num_skipped_tokens(total_computed_tokens)
                    // self.block_size
                )
                new_computed_blocks = new_computed_blocks[num_skipped_blocks:]
                num_local_blocks = num_skipped_blocks + len(new_computed_blocks)
                num_hit_blocks = max(
                    num_local_blocks, cdiv(total_computed_tokens, self.block_size)
                )
                num_external_blocks = num_hit_blocks - num_local_blocks
            num_table_new_blocks = max(num_required_blocks - num_hit_blocks, 0)
            if num_table_new_blocks > 0:
                table_cap = 1 if blocks_allocated else 1 + self.num_speculative_blocks
                num_table_new_blocks = min(num_table_new_blocks, table_cap)

            has_partial_hit = (
                self._has_partial_local_hit(
                    new_computed_blocks, num_local_computed_tokens
                )
                or request_id in self._partial_hit_reqs
            )
            checkpoint_position = self._select_prefill_checkpoint(
                total_computed_tokens,
                num_tokens,
                prefill_end,
                num_prompt_tokens,
                retention_interval,
            )
            num_new_blocks = (
                num_table_new_blocks
                + int(has_partial_hit)
                + int(checkpoint_position > 0)
            )
            num_evictable_computed_blocks = self._get_num_evictable_blocks(
                new_computed_blocks
            )
            return num_new_blocks + num_external_blocks + num_evictable_computed_blocks

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        if request_id in self._k31_kfree_released:
            # K31_R2D_KFREE: keep the table positional (null-padded) so
            # length-based logic holds; the worker addresses this request's
            # state through its R2d regions / scratch block.
            req_blocks = self.req_to_blocks[request_id]
            n = num_tokens_main_model if self.prefix_caching else num_tokens
            need = (
                cdiv(n, self.block_size)
                + self.num_speculative_blocks
                - len(req_blocks)
            )
            if need > 0:
                req_blocks.extend([self._null_block] * need)
            return []
        if not self.prefix_caching:
            # Allocate extra `num_speculative_blocks` blocks for
            # speculative decoding (MTP/EAGLE) with linear attention.
            if self.num_speculative_blocks > 0:
                num_tokens += self.block_size * self.num_speculative_blocks
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model
            )
        else:
            # We don't allocate blocks for lookahead tokens with prefix caching: if
            # x * block_size tokens are scheduled, num_tokens is
            # x * block_size + num_lookahead_tokens and breaks the alignment.
            # We can ignore lookahead tokens because current draft models don't have
            # mamba layers.
            num_tokens = num_tokens_main_model
            req_blocks = self.req_to_blocks[request_id]
            # NOTE(tdouble): this is an over-estimate of how many blocks we need because
            # num_tokens can include draft tokens that will later be rejected.
            num_required_blocks = (
                cdiv(num_tokens, self.block_size) + self.num_speculative_blocks
            )
            partial_hit = self._partial_hit_reqs.get(request_id)
            has_partial_hit = partial_hit is not None
            prev_block_len = len(req_blocks)
            blocks_allocated = request_id in self._allocated_block_reqs

            if num_required_blocks > prev_block_len:
                # Record the last state block
                if blocks_allocated:
                    # We always save the running state at the last
                    # (1 + num_speculative_blocks) block
                    self.last_state_block_idx[request_id] = (
                        prev_block_len - 1 - self.num_speculative_blocks
                    )
                elif prev_block_len > 0:
                    # When a new request hits the prefix cache, the last block
                    # saves the hit state.
                    self.last_state_block_idx[request_id] = prev_block_len - 1

                num_skipped_blocks = (
                    num_required_blocks - self.num_speculative_blocks - 1
                )
                if prev_block_len < num_skipped_blocks:
                    req_blocks.extend(
                        [
                            self._null_block
                            for _ in range(prev_block_len, num_skipped_blocks)
                        ]
                    )

                if blocks_allocated:
                    # Relocate exclusively owned scratch blocks this step leaves behind.
                    for block_idx in range(
                        prev_block_len - self.num_speculative_blocks, prev_block_len
                    ):
                        if block_idx < num_skipped_blocks:
                            self._relocate_speculative_block(req_blocks, block_idx)
                        else:
                            break
                num_table_new_blocks = num_required_blocks - len(req_blocks)
            else:
                num_table_new_blocks = 0

            num_new_blocks = num_table_new_blocks + int(has_partial_hit)
            # `num_required_blocks` might be less than `len(req_blocks)` if blocks are
            # over-allocated at last round.
            if num_new_blocks == 0:
                self._allocated_block_reqs.add(request_id)
                return []

            max_table_new_blocks = (
                1 if blocks_allocated else 1 + self.num_speculative_blocks
            )
            assert num_table_new_blocks <= max_table_new_blocks
            new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
            returned_blocks = req_blocks[prev_block_len:]
            if partial_hit is not None:
                block_idx, source_block = partial_hit
                cow_block = new_blocks[0]
                new_blocks = new_blocks[1:]
                if blocks_allocated:
                    # The worker block table of a running request is
                    # append-only, so the request must stay on
                    # source_block. Move the cache entry to cow_block
                    # instead; the queued copy fills it before forward
                    # overwrites source_block.
                    assert req_blocks[block_idx] is source_block
                    self.block_pool.move_block_hashes(source_block, cow_block)
                    self._pending_cow_copies.append((source_block, cow_block))
                    source_block.ref_cnt += 1
                    producer_tail = self._producer_partial_tail_reqs.pop(
                        request_id, None
                    )
                    if producer_tail is not None:
                        marker_block, boundary_tokens = producer_tail
                        assert marker_block is source_block
                        # This CoW preserved a producer's own boundary
                        # state in cow_block; hand it to the connector for
                        # partial-tail offload once the copy has run.
                        self._pending_boundary_state_offloads.append(
                            (
                                request_id,
                                self.kv_cache_group_id,
                                cow_block,
                                boundary_tokens,
                            )
                        )
                else:
                    self._apply_cow(request_id, block_idx, source_block, cow_block)
                    returned_blocks = [cow_block] + returned_blocks
            req_blocks.extend(new_blocks)
            self._allocated_block_reqs.add(request_id)
            self._partial_hit_reqs.pop(request_id, None)
            returned_blocks.extend(new_blocks)
            return returned_blocks

    def prepare_prefill_checkpoint(
        self,
        request: Request | None,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> tuple[int, KVCacheBlock] | None:
        """Skip any mid-block input slot crossed by this prefill chunk and
        allocate/cache its detached checkpoint, returning `(offset, block)`."""
        if request is not None and request.request_id in self._k31_kfree_released:
            return None  # K31_R2D_KFREE: no pool block holds its state
        prompt_tokens = (
            request.num_prompt_tokens if request is not None else num_prompt_tokens
        )
        if not self.prefix_caching or not self._is_prefill_chunk(
            total_computed_tokens, num_tokens_main_model, prefill_end, prompt_tokens
        ):
            return None
        if request is not None:
            # The chunk writes no table state below its running block. A block
            # there holds the mid-block input state it jumps past, or nothing if
            # an earlier, shorter allocation in this step left it. Skip it in
            # `cache_blocks` and `cache_blocks_on_free`.
            blocks = self.req_to_blocks[request.request_id]
            for idx in range(
                total_computed_tokens // self.block_size,
                cdiv(num_tokens_main_model, self.block_size) - 1,
            ):
                if blocks[idx].is_null:
                    continue
                self.num_cached_block[request.request_id] = max(
                    self.num_cached_block.get(request.request_id, 0), idx + 1
                )
                self._mid_block_states.setdefault(request.request_id, set()).add(idx)
        ckpt_pos = self._select_prefill_checkpoint(
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            prompt_tokens,
            retention_interval,
        )
        if ckpt_pos == 0:
            return None
        block = self.block_pool.get_new_blocks(1)[0]
        offset = ckpt_pos - total_computed_tokens
        if request is not None:
            if (
                self.block_pool.cache_partial_block(
                    request=request,
                    block=block,
                    num_tokens=ckpt_pos,
                    kv_cache_group_id=self.kv_cache_group_id,
                    block_size=self.block_size,
                )
                is not None
            ):
                self._record_cached_boundary(request.request_id, block)
            self._pending_prefill_checkpoints[request.request_id] = (offset, block)
        return (offset, block)

    def take_pending_prefill_checkpoints(
        self,
    ) -> dict[str, tuple[int, KVCacheBlock]]:
        """Drain pending detached prefill checkpoints for this step."""
        pending = self._pending_prefill_checkpoints
        self._pending_prefill_checkpoints = {}
        return pending

    def estimate_cached_tokens(self, request_id: str) -> int:
        cached = super().estimate_cached_tokens(request_id)
        if (
            self.prefix_caching
            and (tip := self._req_tip.get(request_id)) is not None
            and self.block_pool.get_cached_block(tip[1], [self.kv_cache_group_id])
            is not None
        ):
            return max(cached, tip[0])
        return cached

    def _relocate_speculative_block(
        self, req_blocks: list[KVCacheBlock], block_idx: int
    ) -> None:
        block = req_blocks[block_idx]
        assert self.block_pool.is_block_writable(block), (
            "Speculative Mamba blocks must be exclusively owned and unhashed "
            "before relocation"
        )
        req_blocks.append(block)
        req_blocks[block_idx] = self._null_block

    def unkey_uncomputed_states(
        self, request_id: str, num_computed_tokens: int, prefill_end: int
    ) -> None:
        """Un-key the states an earlier allocation of this prefill chunk keyed
        in this step past the computed tokens. The scheduler's leftover-budget
        fill re-allocates a chunk to a later end in the same step; forward
        writes no state at the old end, and the grown chunk keys what it
        writes, as if it had been scheduled whole."""
        if not self.prefix_caching or num_computed_tokens >= prefill_end:
            return
        stale: set[int] = set()
        if checkpoint := self._pending_prefill_checkpoints.pop(request_id, None):
            block = checkpoint[1]
            stale.add(block.block_id)
            self.block_pool._maybe_evict_cached_block(block)
            self.block_pool.free_blocks([block])
        blocks = self.req_to_blocks.get(request_id, [])
        for idx in range(num_computed_tokens // self.block_size, len(blocks)):
            block = blocks[idx]
            if (
                block.block_hash_num_tokens or 0
            ) > num_computed_tokens and self.block_pool.is_block_unmaterialized(block):
                self.block_pool._maybe_evict_cached_block(block)
                stale.add(block.block_id)
                if self.num_cached_block.get(request_id, 0) > idx:
                    self.num_cached_block[request_id] = idx
        if not stale:
            return
        tail = self._producer_partial_tail_reqs.get(request_id)
        if tail is not None and tail[0].block_id in stale:
            del self._producer_partial_tail_reqs[request_id]
            self._partial_hit_reqs.pop(request_id, None)
        self._pending_boundary_state_offloads = [
            entry
            for entry in self._pending_boundary_state_offloads
            if entry[0] != request_id or entry[2].block_id not in stale
        ]

    def finalize_partial_tail_offload(
        self,
        request_id: str,
        num_computed_tokens: int,
        num_in_flight_tokens: int,
    ) -> tuple[int, KVCacheBlock, int] | None:
        if not self.prefix_caching:
            return None
        producer_tail = self._producer_partial_tail_reqs.pop(request_id, None)
        if producer_tail is None:
            return None
        source_block, boundary_tokens = producer_tail
        if num_in_flight_tokens != 0 or num_computed_tokens != boundary_tokens:
            return None
        return self.kv_cache_group_id, source_block, boundary_tokens

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._k31_kfree_released.discard(request_id)
        if self.prefix_caching:
            self._allocated_block_reqs.discard(request_id)
            self.last_state_block_idx.pop(request_id, None)
            self._num_retired_blocks.pop(request_id, None)
            self._decode_resume_blocks.pop(request_id, None)
            self._mid_block_states.pop(request_id, None)
            self._producer_partial_tail_reqs.pop(request_id, None)
            self._req_hit.pop(request_id, None)
            self._req_tip.pop(request_id, None)
            # An offer is only guaranteed to hold committed bytes until the end
            # of the pass that made it. This request's blocks are going back to
            # the pool now, so drop its not-yet-offered hand-offs rather than
            # let a connector claim a block another request may already have
            # been handed.
            self._pending_boundary_state_offloads = [
                entry
                for entry in self._pending_boundary_state_offloads
                if entry[0] != request_id
            ]
            # Roll back any un-drained detached checkpoint allocated earlier in
            # this same step (e.g. PRIORITY preemption before step execution).
            if (
                pending_ckpt := self._pending_prefill_checkpoints.pop(request_id, None)
            ) is not None:
                self.block_pool._maybe_evict_cached_block(pending_ckpt[1])
                self.block_pool.free_blocks([pending_ckpt[1]])
        return super().pop_blocks_for_free(request_id)

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        """Get the number of tokens whose mamba state are not needed anymore. Mamba only
        need to keep the state of the last computed token, so we return
        num_computed_tokens - 1.
        """
        return num_computed_tokens - 1

    def _record_cached_boundary(self, request_id: str, block: KVCacheBlock) -> None:
        assert block.block_hash is not None and block.block_hash_num_tokens is not None
        self._record_tip(request_id, block)
        self._pending_boundary_state_offloads.append(
            (request_id, self.kv_cache_group_id, block, block.block_hash_num_tokens)
        )

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if request.request_id in self._k31_kfree_released:
            return  # K31_R2D_KFREE: decode-time states live in the R2d regions
        num_cached_blocks_before = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )
        num_cached_blocks_after = self.num_cached_block.get(request.request_id, 0)
        if self.prefix_caching:
            self._cache_partial_tail_block(request, num_tokens)
            if num_cached_blocks_after > num_cached_blocks_before:
                blocks = self.req_to_blocks[request.request_id]
                for idx in range(num_cached_blocks_before, num_cached_blocks_after):
                    block = blocks[idx]
                    # Skip null blocks (skipped mamba states) and blocks that
                    # were not cached this step — with sparse retention
                    # (reachable_block_mask) the intermediate state snapshots
                    # carry no hash.
                    if block.is_null or block.block_hash is None:
                        continue
                    self._record_cached_boundary(request.request_id, block)

    def _decode_resume_block_idx(
        self, request_id: str, processed_tokens: int, num_prompt_tokens: int
    ) -> int | None:
        """Index of the state block at the latest common boundary past the
        prompt, or `None` if there is none."""
        boundary = round_down(processed_tokens, self.scheduler_block_size)
        idx = boundary // self.block_size - 1
        if idx < num_prompt_tokens // self.block_size:
            return None
        blocks = self.req_to_blocks.get(request_id, ())
        if idx < len(blocks) and blocks[idx].is_null:
            return None
        if self.prefix_caching and idx in self._mid_block_states.get(request_id, ()):
            return None
        return idx

    def cache_retained_blocks(self, request: Request) -> None:
        """Cache the held latest decode-crossed boundary state."""
        if request.request_id in self._k31_kfree_released:
            return  # K31_R2D_KFREE: no pool blocks hold its states
        if self.keep_decode_resume_state:
            blocks = self.req_to_blocks.get(request.request_id, [])
            idx = self._decode_resume_block_idx(
                request.request_id,
                max(0, request.num_computed_tokens - request.num_in_flight_tokens),
                request.num_prompt_tokens,
            )
            num_hashed_tokens = (
                len(request.block_hashes) * self.block_pool.hash_block_size
            )
            if (
                idx is not None
                and idx < len(blocks)
                and not blocks[idx].is_null
                and blocks[idx].block_hash is None
                and num_hashed_tokens >= (idx + 1) * self.block_size
            ):
                self.block_pool.cache_full_blocks(
                    request=request,
                    blocks=blocks,
                    num_cached_blocks=idx,
                    num_full_blocks=idx + 1,
                    block_size=self.block_size,
                    kv_cache_group_id=self.kv_cache_group_id,
                    materialized=True,
                )
                self._record_tip(request.request_id, blocks[idx])

    def cache_blocks_on_free(self, request: Request) -> None:
        """Cache the held latest decode-crossed boundary state and deprioritize
        superseded states."""
        self.cache_retained_blocks(request)
        if self.enable_caching:
            self._deprioritize_superseded_state(request)

    def _record_tip(self, request_id: str, block: KVCacheBlock) -> None:
        if block.block_hash is None or block.block_hash_num_tokens is None:
            return
        prev = self._req_tip.get(request_id)
        if prev is None or block.block_hash_num_tokens > prev[0]:
            self._req_tip[request_id] = (
                block.block_hash_num_tokens,
                get_block_hash(block.block_hash),
            )

    def _deprioritize_superseded_state(self, request: Request) -> None:
        hit_hash = self._req_hit.pop(request.request_id, None)
        tip = self._req_tip.pop(request.request_id, None)
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return

        pool = self.block_pool
        gids = [self.kv_cache_group_id]
        tips = self._tips

        align = self.cache_hit_alignment_tokens
        j_idx = (
            request.shared_prefix_boundary // align * align // pool.hash_block_size - 1
        )
        junction_hash = (
            request.block_hashes[j_idx]
            if 0 <= j_idx < len(request.block_hashes)
            else None
        )
        if junction_hash is not None:
            tips.pop(junction_hash, None)

        tip_hash = tip[1] if tip is not None else None
        if tip_hash is None or tip_hash in (hit_hash, junction_hash):
            return

        if hit_hash is None or hit_hash not in tips:
            tips[tip_hash] = None
        elif (prev := tips[hit_hash]) == _FALLBACK_TIP:
            # Shared fork point: stop tracking so it stays in normal LRU.
            tips.pop(hit_hash)
            tips[tip_hash] = None
        else:
            tips[hit_hash] = _FALLBACK_TIP
            tips[tip_hash] = hit_hash
            if (
                prev is not None
                and tips.pop(prev, None) is not None
                and (stale := pool.get_cached_block(prev, gids))
            ):
                pool.deprioritize_blocks(stale)

        if len(tips) > pool.num_gpu_blocks:
            self._tips = {
                h: v
                for h, v in tips.items()
                if pool.get_cached_block(h, gids) is not None
            }

    def reset_prefix_cache(self) -> None:
        if self.prefix_caching:
            self._tips.clear()
            self._req_hit.clear()
            self._req_tip.clear()

    def new_step_starts(self) -> None:
        super().new_step_starts()
        if self._pending_prefill_checkpoints:
            self.block_pool.free_blocks(
                [blk for _, blk in self._pending_prefill_checkpoints.values()]
            )
            self._pending_prefill_checkpoints.clear()

    def _cache_partial_tail_block(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHashWithGroupId | None:
        hash_block_size = self.block_pool.hash_block_size
        if num_tokens <= 0 or num_tokens % hash_block_size != 0:
            return None
        latest_prompt_hash_boundary = get_reusable_prefix_length(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
            alignment_tokens=hash_block_size,
        )
        # The junction is the other position a sibling resumes at: where one was
        # observed to stop, and where the scheduler already ends a chunk. Bounded
        # to the prompt chunk being computed -- during decode the target is the
        # running state block, mutated in place, which equals what its key
        # promises only after that step's forward.
        if num_tokens != latest_prompt_hash_boundary and not (
            self.shared_prefix_checkpoint
            and num_tokens == request.shared_prefix_boundary
            and request.num_computed_tokens < num_tokens <= request.num_prompt_tokens
        ):
            return None

        block_idx = cdiv(num_tokens, self.block_size) - 1
        blocks = self.req_to_blocks[request.request_id]
        if block_idx >= len(blocks):
            return None
        source_block = blocks[block_idx]
        # The final chunk caches only up to its last full block, which can end
        # before the running block.
        if source_block.is_null or block_idx in self._mid_block_states.get(
            request.request_id, ()
        ):
            return None
        # Already keyed here by a hit or an earlier step; re-caching would
        # mark it cached this step and defer every sibling that hits it.
        if source_block.block_hash_num_tokens == num_tokens:
            return None

        partial_hash = self.block_pool.cache_partial_block(
            request=request,
            block=source_block,
            num_tokens=num_tokens,
            kv_cache_group_id=self.kv_cache_group_id,
            block_size=self.block_size,
        )
        if partial_hash is not None:
            self._record_tip(request.request_id, source_block)
        if partial_hash is not None and num_tokens % self.block_size:
            self._partial_hit_reqs[request.request_id] = (block_idx, source_block)
            self.num_cached_block[request.request_id] = block_idx
            # Producer of this partial tail: the boundary state currently lives
            # in ``source_block`` but the next step's forward overwrites it. The
            # upcoming CoW copies it into a durable cow_block; record the req so
            # allocate_new_blocks hands that block to the connector for offload.
            self._producer_partial_tail_reqs[request.request_id] = (
                source_block,
                num_tokens,
            )
        return partial_hash


class CrossAttentionManager(SingleTypeKVCacheManager):
    """Manager for cross-attention KV cache in encoder-decoder models."""

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        # Cross-attention caches encoder states (e.g., 1500 for Whisper).
        max_encoder_len = vllm_config.scheduler_config.max_num_encoder_input_tokens
        return cdiv(max_encoder_len, block_size)

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        # We do not cache blocks for cross-attention to be shared between
        # requests, so  `new_computed_blocks` should always be empty.
        assert len(new_computed_blocks) == 0

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        # Cross-attention does not use prefix caching / external KV loads.
        return

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        # We do not cache blocks for cross-attention to be shared between
        # requests, so this method is not relevant.
        raise ValueError("Should not be called as prefix caching is disabled.")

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
        # Cross-attention does not benefit from prefix caching since:
        # 1. Encoder states are unique per request (different audio/image
        #    inputs)
        # 2. Encoder states are computed once per request, not incrementally
        # 3. No reusable prefix exists between different multimodal inputs
        # Return empty blocks to indicate no cache hits
        raise NotImplementedError("CrossAttentionManager does not support caching")


class SinkFullAttentionManager(FullAttentionManager):
    @dataclass(frozen=True, kw_only=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        sink_len: int

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert isinstance(self.manager_config.params, SinkFullAttentionManager.Params)
        sink_len = self.manager_config.params.sink_len
        assert sink_len > 0 and sink_len % self.block_size == 0


class HiSparseHostManager(FullAttentionManager):
    """Host-tier manager with a private pool; publishes hashes once host-synced.

    Every page gets a host block: allocation fails when the host pool cannot
    back it, so each device page can be written back and later released.
    """

    supports_fine_grained_hash_lookup: ClassVar[bool] = False

    coordinator: "HiSparseCoordinator | None" = None
    # The host tier keeps prefixes the device groups have already lost.
    retains_longer_hit = True

    @property
    def records_new_block_ids(self) -> bool:
        return False

    def take_new_block_ids(self) -> list[int]:
        self.new_block_ids = []
        return []

    def bind_host_pool(self, num_blocks: int) -> None:
        """Replace the device pool this group was built with by a host one."""
        device_pool = self.block_pool
        self.block_pool = SharedEventQueueBlockPool(
            num_gpu_blocks=num_blocks,
            enable_caching=self.enable_caching
            and self.prefix_cacheable(self.manager_config),
            hash_block_size=device_pool.hash_block_size,
            num_hash_lookahead_tokens=device_pool.num_hash_lookahead_tokens,
            enable_kv_cache_events=device_pool.enable_kv_cache_events,
            metrics_collector=(
                KVCacheMetricsCollector(device_pool.metrics_collector.sample_rate)
                if device_pool.metrics_collector is not None
                else None
            ),
            medium=MEDIUM_CPU,
            event_owner=device_pool,
        )
        self._null_block = self.block_pool.null_block

    def take_pending_cow_copies(self) -> list[tuple[KVCacheBlock, KVCacheBlock]]:
        """Host copies never reach the worker's generic block-copy path."""
        return []

    def take_host_cow_copies(self) -> list[tuple[KVCacheBlock, KVCacheBlock]]:
        """Drain host copies for the coordinator to hand to the connector."""
        copies = self._pending_cow_copies
        self._pending_cow_copies = []
        return copies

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
        assert self.coordinator is not None
        available = self.block_pool.get_num_free_blocks()
        if apply_admission_cap and total_computed_tokens > num_local_computed_tokens:
            num_tokens += self.coordinator.import_step_tokens
            available -= self.coordinator.reserved_import_pages
            self.coordinator.size_import(request_id, cdiv(num_tokens, self.block_size))
        required = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
        )
        # Host blocks come from a private pool, so they never count against
        # the GPU pool. Use the same admission sentinel as Mamba instead.
        if required > available:
            assert self.coordinator.gpu_pool is not None
            return self.coordinator.gpu_pool.num_gpu_blocks + 1
        return 0

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        if num_external_computed_tokens <= 0:
            return
        # The connector writes these pages; only a successful receive makes
        # them readable, not advancing the request's computed-token count.
        assert self.coordinator is not None
        self.coordinator.record_pending_host_import(
            request_id, num_local_computed_tokens + num_external_computed_tokens
        )
        super().allocate_external_computed_blocks(
            request_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            record_for_zeroing,
            num_tokens_main_model,
        )
        self.coordinator.update_import_reservation(
            request_id, len(self.req_to_blocks[request_id])
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        new_blocks = super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model
        )
        if new_blocks:
            assert self.coordinator is not None
            self.coordinator.update_import_reservation(
                request_id, len(self.req_to_blocks[request_id])
            )
        return new_blocks

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        assert self.coordinator is not None
        self.coordinator.publish_when_host_synced(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )

    def publish_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        assert self.coordinator is not None
        self.coordinator.free(request_id)
        return super().pop_blocks_for_free(request_id)


class _HiSparseAuxiliaryManager(SingleTypeKVCacheManager):
    """Base for ephemeral groups whose host group owns prefix caching."""

    coordinator: "HiSparseCoordinator | None" = None
    zeroes_new_blocks: ClassVar[bool] = False

    @classmethod
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        return False

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        return None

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
        return tuple([] for _ in kv_cache_group_ids), 0


class HiSparseHotManager(_HiSparseAuxiliaryManager):
    """Allocate a hot buffer only after a request acquires CPU-only history."""

    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        blocks_per_request: int

    uses_slot_mapping: ClassVar[bool] = False
    block_table_token_alignment: ClassVar[int | None] = None

    @classmethod
    def max_allocated_blocks_per_request(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
    ) -> int:
        assert isinstance(config.params, HiSparseHotManager.Params)
        return config.params.blocks_per_request

    @classmethod
    def max_num_blocks_per_req(
        cls,
        config: ManagerConfig,
        block_size: int,
        dcp_sharded: bool,
        vllm_config: "VllmConfig",
        max_len: int,
    ) -> int:
        assert isinstance(config.params, HiSparseHotManager.Params)
        return config.params.blocks_per_request

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert isinstance(self.manager_config.params, HiSparseHotManager.Params)
        self.blocks_per_request = self.manager_config.params.blocks_per_request
        self.hot_buffer_requests: set[str] = set()
        self.preallocated: dict[str, list[KVCacheBlock]] = {}

    def request_hot_buffer(self, request_id: str) -> None:
        self.hot_buffer_requests.add(request_id)

    def preallocate(self, request_id: str) -> None:
        """Allocate Hot ahead of the step's allocation, which then reports it."""
        self.request_hot_buffer(request_id)
        self.preallocated[request_id] = self.allocate_new_blocks(request_id, 0, 0)

    def has_hot_buffer(self, request_id: str) -> bool:
        return len(self.req_to_blocks.get(request_id, ())) == self.blocks_per_request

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
        assert not new_computed_blocks
        # A hot buffer is needed to read host-backed history: an external
        # import, a new request resuming a host prefix, or one already asked
        # to transition. Running requests keep their earlier answer.
        host_import = total_computed_tokens > num_local_computed_tokens
        resumes_host_prefix = (
            num_local_computed_tokens > 0 and request_id not in self.num_cached_block
        )
        if host_import or resumes_host_prefix or request_id in self.hot_buffer_requests:
            return self.get_num_required_blocks(request_id)
        return 0

    def get_num_required_blocks(self, request_id: str) -> int:
        return max(
            self.blocks_per_request - len(self.req_to_blocks.get(request_id, ())),
            0,
        )

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        assert not new_computed_blocks
        self.num_cached_block[request_id] = 0
        assert self.coordinator is not None
        if num_local_computed_tokens > 0 or not self.coordinator.device_managers:
            self.request_hot_buffer(request_id)

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        self.request_hot_buffer(request_id)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        # Cold admissions can bypass add_local_computed_blocks.
        self.num_cached_block[request_id] = 0
        if (preallocated := self.preallocated.pop(request_id, None)) is not None:
            return preallocated
        if request_id not in self.hot_buffer_requests:
            return []
        req_blocks = self.req_to_blocks[request_id]
        num_new_blocks = self.blocks_per_request - len(req_blocks)
        if num_new_blocks <= 0:
            return []
        new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
        req_blocks.extend(new_blocks)
        return new_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self.hot_buffer_requests.discard(request_id)
        assert request_id not in self.preallocated
        return super().pop_blocks_for_free(request_id)


class HiSparseDeviceManager(_HiSparseAuxiliaryManager):
    """Track device pages for otherwise host-backed KV."""

    max_admission_blocks_per_request: int

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        return cdiv(min(max_in_flight_tokens, max_model_len), block_size)

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        self.residency_changes: dict[str, dict[int, KVCacheBlock]] = {}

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
        del num_tokens_main_model
        assert not new_computed_blocks
        if total_computed_tokens > num_local_computed_tokens:
            # Keep the last imported page writable, including the last-token
            # replay on a full prompt hit. Only earlier pages stay host-only.
            imported_pages = cdiv(total_computed_tokens, self.block_size)
            existing = len(self.req_to_blocks.get(request_id, ()))
            needs_tail = self.get_device_page(request_id, imported_pages - 1) is None
            return int(needs_tail) + max(
                cdiv(num_tokens, self.block_size) - max(imported_pages, existing), 0
            )
        existing = len(self.req_to_blocks.get(request_id, ()))
        host_pages = cdiv(num_local_computed_tokens, self.block_size)
        required = cdiv(num_tokens, self.block_size)
        if apply_admission_cap:
            required = min(required, self.max_admission_blocks_per_request)
        return max(required - max(existing, host_pages), 0)

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        """Reserve a writable final page; earlier imported pages stay on host."""
        assert num_external_computed_tokens > 0
        num_tokens = num_local_computed_tokens + num_external_computed_tokens
        blocks = self.req_to_blocks[request_id]
        tail_page = (num_tokens - 1) // self.block_size
        if len(blocks) <= tail_page:
            blocks.extend([self._null_block] * (tail_page + 1 - len(blocks)))
        if self.get_device_page(request_id, tail_page) is None:
            blocks[tail_page] = self.block_pool.get_new_blocks(1)[0]

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        assert not new_computed_blocks
        req_blocks = self.req_to_blocks[request_id]
        assert not req_blocks
        num_host_pages = cdiv(num_local_computed_tokens, self.block_size)
        req_blocks.extend([self._null_block] * num_host_pages)
        self.num_cached_block[request_id] = 0
        assert self.coordinator is not None
        self.coordinator.record_host_prefix_hit(request_id, num_host_pages)

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        del num_tokens_main_model
        req_blocks = self.req_to_blocks[request_id]
        num_new_blocks = cdiv(num_tokens, self.block_size) - len(req_blocks)
        if num_new_blocks <= 0:
            return []
        new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
        req_blocks.extend(new_blocks)
        return new_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        assert self.coordinator is not None
        self.coordinator.free(request_id)
        blocks = self.get_residency_row(request_id)
        self.residency_changes.pop(request_id, None)
        super().pop_blocks_for_free(request_id)
        return blocks

    def revive_device_pages(
        self,
        request_id: str,
        page_indices: Sequence[int],
        blocks: Sequence[KVCacheBlock],
    ) -> list[tuple[int, KVCacheBlock]]:
        """Point null prefix pages at pinned GPU copies; return the revived
        `(page, block)` pairs."""
        num_pages = len(self.req_to_blocks.get(request_id, ()))
        candidates = [
            (idx, block) for idx, block in zip(page_indices, blocks) if idx < num_pages
        ]
        current = self.get_residency_pages(request_id, [idx for idx, _ in candidates])
        revived = [
            candidate for candidate, block in zip(candidates, current) if block.is_null
        ]
        if revived:
            self.residency_changes.setdefault(request_id, {}).update(revived)
        return revived

    def drop_device_page(self, request_id: str, page_idx: int) -> KVCacheBlock | None:
        """Stop reading a page from the GPU; return the block it was read from."""
        block = self.get_device_page(request_id, page_idx)
        if block is not None:
            self.drop_device_pages(request_id, (page_idx,))
        return block

    def drop_device_pages(self, request_id: str, page_indices: Sequence[int]) -> None:
        """Stop reading pages from the GPU. Every index must be a device page
        within the request's row."""
        if not page_indices:
            return
        changes = self.residency_changes.setdefault(request_id, {})
        for page_idx in page_indices:
            changes[page_idx] = self._null_block

    def get_device_page(self, request_id: str, page_idx: int) -> KVCacheBlock | None:
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None or page_idx >= len(blocks):
            return None
        block = blocks[page_idx]
        changes = self.residency_changes.get(request_id)
        if changes:
            block = changes.get(page_idx, block)
        return None if block.is_null else block

    def get_residency_pages(
        self, request_id: str, page_indices: Sequence[int]
    ) -> list[KVCacheBlock]:
        """The request's pages with residency changes applied; host-only pages
        are the null block. Every index must be within the request's row."""
        if not page_indices:
            return []
        blocks = self.req_to_blocks[request_id]
        changes = self.residency_changes.get(request_id)
        if not changes:
            return [blocks[idx] for idx in page_indices]
        return [changes.get(idx, blocks[idx]) for idx in page_indices]

    def get_residency_row(self, request_id: str, start: int = 0) -> list[KVCacheBlock]:
        """The request's row from `start` with residency changes applied. Unlike
        `get_device_page`, host-only pages stay as the null block."""
        blocks = self.req_to_blocks.get(request_id, [])[start:]
        changes = self.residency_changes.get(request_id)
        if not changes:
            return blocks
        return [
            changes.get(page_idx, block) for page_idx, block in enumerate(blocks, start)
        ]


# Most specific first: sink managers subclass full attention.
_MANAGER_KINDS: list[tuple[type[SingleTypeKVCacheManager], KVCacheSpecKind]] = [
    (SinkFullAttentionManager, KVCacheSpecKind.SINK_FULL_ATTENTION),
    (FullAttentionManager, KVCacheSpecKind.FULL_ATTENTION),
    (SlidingWindowManager, KVCacheSpecKind.SLIDING_WINDOW),
    (ChunkedLocalAttentionManager, KVCacheSpecKind.CHUNKED_LOCAL_ATTENTION),
    (MambaManager, KVCacheSpecKind.MAMBA),
    (CrossAttentionManager, KVCacheSpecKind.CROSS_ATTENTION),
]
_MLA_KINDS = {
    KVCacheSpecKind.FULL_ATTENTION: KVCacheSpecKind.MLA_ATTENTION,
    KVCacheSpecKind.SLIDING_WINDOW: KVCacheSpecKind.SLIDING_WINDOW_MLA,
}


def get_kv_cache_kind(
    manager_config: ManagerConfig, specs: Iterable[KVCacheSpec]
) -> KVCacheSpecKind:
    """The kind reported for layers with this manager config and these specs,
    in KV cache events and group metadata. A group is MLA only if every layer
    is."""
    kind = next(
        (k for cls, k in _MANAGER_KINDS if issubclass(manager_config.manager_cls, cls)),
        KVCacheSpecKind.UNKNOWN,
    )
    specs = tuple(specs)
    if specs and all(isinstance(spec, MLAAttentionSpec) for spec in specs):
        return _MLA_KINDS.get(kind, kind)
    return kind


def create_single_type_manager(
    kv_cache_group: KVCacheGroup,
    max_in_flight_tokens: int,
    max_model_len: int,
    **kwargs,
) -> SingleTypeKVCacheManager:
    """Get the appropriate manager for a given KV cache group.

    Args:
        kv_cache_group: The KV cache group
        max_in_flight_tokens: The max tokens scheduled but not yet settled
            (one batch per concurrent step); see `VllmConfig.max_in_flight_tokens`
        max_model_len: The maximum context length the model could serve
    Returns:
        An instance of the appropriate SingleTypeKVCacheManager subclass

    """
    manager_class = kv_cache_group.manager_cls
    # SlidingWindow / ChunkedLocalAttention managers recycle blocks;
    # the runtime admission cap must match the recycling-aware bound the
    # startup pool sizer uses (single source of truth: `max_admission_blocks`).
    # R-SWA also recycles gap blocks but peak physical KV still fits the
    # full-attention bound (prefix + window <= max_model_len), so it inherits
    # FullAttentionManager sizing without a separate admission cap.
    max_admission_blocks = manager_class.max_admission_blocks(
        kv_cache_group.manager_config,
        kv_cache_group.block_size,
        max_in_flight_tokens=max_in_flight_tokens,
        max_model_len=max_model_len,
    )
    if max_admission_blocks is not None:
        kwargs["max_admission_blocks_per_request"] = max_admission_blocks
    manager = manager_class(kv_cache_group, **kwargs)
    return manager
