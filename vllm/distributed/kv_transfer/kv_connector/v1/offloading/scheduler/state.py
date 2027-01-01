# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice
from math import gcd
from typing import Any, NamedTuple, overload

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventGroupSpec,
    get_offloading_event_group_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    is_mamba_prefix_caching_group,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    RSWAManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, ManagerConfig
from vllm.v1.kv_offload.base import (
    Locality,
    Medium,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    RequestOffloadingContext,
    StoreTrigger,
    TierFilter,
    TierMatcher,
    make_offload_key,
)
from vllm.v1.kv_offload.config import get_int_option
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.request import Request

logger = init_logger(__name__)

KV_LOAD_TIERS_KEY = "kv_load_tiers"
MATCHER_MEDIUM_KEY = "medium"
MATCHER_LOCALITY_KEY = "locality"


class GroupOffloadConfig(NamedTuple):
    group_idx: int
    tokens_per_block: int
    tokens_per_chunk: int
    hashes_per_chunk: int
    # KV cache spec metadata propagated onto emitted BlockStored events so
    # KV-aware consumers can classify and filter the group.
    kv_event_group_spec: OffloadingEventGroupSpec
    # None below means full attention
    sliding_window_size_in_chunks: int | None
    # The group's block size before DCP scaling.
    block_size: int
    manager_config: ManagerConfig
    # Partial-tail data for this group comes from the scheduler's CoW hand-off
    # rather than the request block table.
    requires_cow_source: bool = False
    # Blocks at the end of each stored chunk that must be readable by a hit.
    required_suffix_blocks: int = 0
    # Tokens a sliding-window group attends back to; 0 for other groups.
    sliding_window_reach: int = 0
    # Tokens before the end of a hit that it reads. A recurrent state is one.
    load_reach: int = 1
    # Whether that reach is before the end of the request instead (DFlash).
    reaches_from_request_end: bool = False
    # Set if a hit reads only the attention chunk it ends in, from its start.
    attention_chunk_size: int | None = None

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]:
        return self.manager_config.manager_cls

    @property
    def frees_running_blocks(self) -> bool:
        """Whether blocks of a running request can be freed and reused."""
        return self.sliding_window_size_in_chunks is not None or issubclass(
            self.manager_cls, RSWAManager
        )

    def partial_tail_chunk_ends(
        self, boundary: int, num_request_tokens: int
    ) -> list[int]:
        """End tokens of the chunks that a partial-tail hit at `boundary` reads,
        without the complete chunks of a full-attention group."""
        end_chunk = cdiv(boundary, self.tokens_per_chunk)
        start_chunk = end_chunk - 1
        if self.reaches_from_request_end:
            # The window can start in a complete chunk before the tail.
            start_chunk = self.load_start_chunk(boundary, num_request_tokens)
        return [
            min((chunk_idx + 1) * self.tokens_per_chunk, boundary)
            for chunk_idx in range(start_chunk, end_chunk)
        ]

    def num_unwritten_chunks(self, num_hit_tokens: int, num_tokens: int) -> int:
        """Leading chunks a hit does not fill: it starts at the first chunk read."""
        first_read_chunk = self.cache_hit_first_chunk(num_tokens)
        if first_read_chunk is None:
            return 0
        return min(cdiv(num_hit_tokens, self.tokens_per_chunk), first_read_chunk)

    def cache_hit_first_chunk(self, num_tokens: int) -> int | None:
        """First chunk a DFlash hit for `num_tokens` reads; None for other groups."""
        if not self.reaches_from_request_end:
            return None
        return max(num_tokens - self.load_reach, 0) // self.tokens_per_chunk

    def load_start_chunk(self, num_tokens: int, num_request_tokens: int) -> int:
        """First chunk that a hit of `num_tokens` reads, or its end if it reads none."""
        if self.sliding_window_size_in_chunks is None:
            return 0
        if self.attention_chunk_size is not None:
            # The next token attends only within its attention chunk, and the
            # allocator nulls the blocks before that chunk.
            start = round_down(num_tokens, self.attention_chunk_size)
            if start == num_tokens:
                return cdiv(num_tokens, self.tokens_per_chunk)
            return start // self.tokens_per_chunk
        anchor_chunk = self.cache_hit_first_chunk(num_request_tokens)
        if anchor_chunk is not None:
            return min(anchor_chunk, cdiv(num_tokens, self.tokens_per_chunk))
        return max(num_tokens - self.load_reach, 0) // self.tokens_per_chunk


def resolve_mamba_align_size(
    spec: "OffloadingSpec", kv_cache_config: KVCacheConfig
) -> int | None:
    """Scan all KV cache groups in *spec* and return the single mamba alignment
    size, or None if no group requires mamba alignment.

    For Mamba groups with prefix caching the hit window must be rounded down
    to a multiple of the offloaded chunk size. Asserts that all such groups
    agree on the same value.
    """
    mamba_align_size: int | None = None
    for group in spec.config.groups:
        tokens_per_block = group.tokens_per_block
        if is_mamba_prefix_caching_group(
            kv_cache_config.kv_cache_groups[group.group_id]
        ):
            tokens_per_chunk = tokens_per_block * spec.blocks_per_chunk
            assert mamba_align_size is None or mamba_align_size == tokens_per_chunk
            mamba_align_size = tokens_per_chunk
    return mamba_align_size


class SchedulerOffloadConfig(NamedTuple):
    kv_group_configs: tuple[GroupOffloadConfig, ...]
    blocks_per_chunk: int
    tokens_per_hash: int
    num_workers: int
    offload_prompt_only: bool
    supports_partial_tail: bool
    scheduler_block_size: int
    alignment_tokens: int | None = None
    retention_interval: int | None = None
    dcp_world_size: int = 1
    sync_load_budget_bytes: int = 0
    # KV bytes per token on one worker, summed over the offloaded groups.
    kv_bytes_per_token: int = 0

    # Lookahead block hashes already cover positions past the computed tokens.
    num_hash_lookahead_tokens: int = 0
    cache_hit_alignment_tokens: int | None = None
    store_triggers: tuple[StoreTrigger, ...] = (StoreTrigger.ON_COMPUTE,)

    @property
    def supports_handoff(self) -> bool:
        """Whether the KV cache manager can hand off state blocks."""
        return any(cfg.requires_cow_source for cfg in self.kv_group_configs)

    @property
    def partial_tail_block_size(self) -> int:
        if not self.supports_partial_tail:
            return 0
        assert self.alignment_tokens is not None
        return self.alignment_tokens

    @classmethod
    def from_spec(
        cls,
        spec: OffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> "SchedulerOffloadConfig":
        # Determine the alignment token count from the full-attention group(s).
        # This is the tokens_per_chunk of the full-attention group; load
        # hits are always aligned to this boundary, so SWA blocks earlier in
        # each segment can never serve a load hit. Relevant for hybrid
        # architectures like DeepSeek V4 (MLA + SWA groups).
        full_attn_tokens_per_chunk: set[int] = set()
        for group in spec.config.groups:
            if group.sliding_window_size_in_chunks is None:
                full_attn_tokens_per_chunk.add(
                    group.tokens_per_block * spec.blocks_per_chunk
                )

        # Only apply the optimization if there's a single consistent
        # full-attention alignment size.  For pure SWA/Mamba models (no
        # full-attention groups), fall back to the largest SWA/Mamba
        # tokens_per_chunk so retention_interval has a boundary
        # granularity to work with.
        alignment_tokens: int | None = None
        if len(full_attn_tokens_per_chunk) == 1:
            alignment_tokens = full_attn_tokens_per_chunk.pop()
        elif not full_attn_tokens_per_chunk:
            all_tokens_per_chunk = [
                tpb * spec.blocks_per_chunk for tpb in spec.tokens_per_block
            ]
            if all_tokens_per_chunk:
                alignment_tokens = max(all_tokens_per_chunk)

        retention_interval = vllm_config.cache_config.prefix_cache_retention_interval
        # Same common grid Core rounds the retained decode state to.
        scheduler_block_size, _ = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )

        chunk_size_gcd = gcd(*spec.tokens_per_block) * spec.blocks_per_chunk
        kv_group_configs_list: list[GroupOffloadConfig] = []
        for group in spec.config.groups:
            group_id = group.group_id
            tokens_per_block = group.tokens_per_block
            tokens_per_chunk = tokens_per_block * spec.blocks_per_chunk
            kv_cache_group = kv_cache_config.kv_cache_groups[group_id]
            manager_cls = kv_cache_group.manager_cls
            manager_params = kv_cache_group.manager_config.params
            required_suffix_blocks = 0
            sliding_window_reach = 0
            if issubclass(manager_cls, SlidingWindowManager):
                # A shorter hit can end in any chunk, one token early for
                # logits or at another group's chunk boundary.
                max_hit_shift = max(1, tokens_per_chunk - chunk_size_gcd)
                sliding_window_reach = kv_cache_group.sliding_window_reach
                required_suffix_blocks = cdiv(
                    sliding_window_reach + max_hit_shift,
                    tokens_per_block,
                )
            kv_group_configs_list.append(
                GroupOffloadConfig(
                    group_idx=group_id,
                    tokens_per_block=tokens_per_block,
                    tokens_per_chunk=tokens_per_chunk,
                    hashes_per_chunk=tokens_per_chunk // spec.tokens_per_hash,
                    required_suffix_blocks=required_suffix_blocks,
                    sliding_window_reach=sliding_window_reach,
                    load_reach=max(kv_cache_group.sliding_window_reach, 1),
                    reaches_from_request_end=issubclass(
                        manager_cls, DFlashSlidingWindowManager
                    ),
                    attention_chunk_size=(
                        manager_params.attention_chunk_size
                        if isinstance(
                            manager_params, ChunkedLocalAttentionManager.Params
                        )
                        else None
                    ),
                    sliding_window_size_in_chunks=group.sliding_window_size_in_chunks,
                    block_size=kv_cache_group.block_size,
                    manager_config=kv_cache_group.manager_config,
                    kv_event_group_spec=get_offloading_event_group_spec(kv_cache_group),
                    requires_cow_source=is_mamba_prefix_caching_group(kv_cache_group),
                )
            )
        kv_group_configs = tuple(kv_group_configs_list)
        has_partial_recurrent_group = any(
            config.requires_cow_source for config in kv_group_configs
        )
        store_triggers = spec.store_triggers
        if (
            StoreTrigger.ON_PREEMPTION in store_triggers
            and has_partial_recurrent_group
            and (retention_interval != 0 or spec.blocks_per_chunk != 1)
        ):
            raise ValueError(
                "store_trigger='on_preemption' with Mamba prefix caching requires "
                "prefix_cache_retention_interval=0 and blocks_per_chunk=1."
            )
        # Store sub-block tails only when core can reuse them. Recurrent blocks
        # stay unsharded under DCP and must divide the full-attention chunk.
        dcp_world_size = vllm_config.parallel_config.max_dcp_size
        cache_hit_alignment = kv_cache_config.cache_hit_alignment_tokens
        supports_partial_tail = (
            spec.blocks_per_chunk == 1
            and alignment_tokens is not None
            and cache_hit_alignment is not None
            and cache_hit_alignment < alignment_tokens
            and has_partial_recurrent_group
            and all(
                config.sliding_window_size_in_chunks is None
                or (
                    (config.requires_cow_source or config.reaches_from_request_end)
                    and alignment_tokens % config.tokens_per_block == 0
                    and config.tokens_per_block % spec.tokens_per_hash == 0
                )
                for config in kv_group_configs
            )
            and spec.tokens_per_hash % dcp_world_size == 0
        )

        if retention_interval is not None and retention_interval != 0:
            if kv_cache_config.has_mamba_layers:
                raise ValueError(
                    f"prefix_cache_retention_interval ({retention_interval}) "
                    "must be 0 or None for models with Mamba KV cache groups."
                )
            if retention_interval < 0:
                raise ValueError(
                    f"prefix_cache_retention_interval "
                    f"({retention_interval}) must be non-negative."
                )
            for config in kv_group_configs:
                if (
                    config.sliding_window_size_in_chunks is not None
                    and retention_interval % config.tokens_per_chunk != 0
                ):
                    raise ValueError(
                        f"prefix_cache_retention_interval "
                        f"({retention_interval}) must be a multiple of "
                        f"tokens_per_chunk ({config.tokens_per_chunk})."
                    )

        # Per-step KV bytes (per worker) loaded within the step (0 disables).
        sync_load_budget_bytes = get_int_option(
            spec.extra_config, "sync_load_budget_bytes", 0
        )
        if sync_load_budget_bytes < 0:
            raise ValueError(
                f"sync_load_budget_bytes "
                f"({sync_load_budget_bytes}) must be non-negative."
            )
        if sync_load_budget_bytes and has_partial_recurrent_group:
            # Sync loads are not yet ordered before the Mamba state pre-copy (#70632).
            logger.warning_once(
                "sync_load_budget_bytes=%d is not supported for models with "
                "Mamba layers yet; loading CPU hits asynchronously instead.",
                sync_load_budget_bytes,
            )
            sync_load_budget_bytes = 0

        return cls(
            num_workers=vllm_config.parallel_config.world_size,
            kv_group_configs=kv_group_configs,
            blocks_per_chunk=spec.blocks_per_chunk,
            tokens_per_hash=spec.tokens_per_hash,
            offload_prompt_only=spec.offload_prompt_only,
            supports_partial_tail=supports_partial_tail,
            alignment_tokens=alignment_tokens,
            retention_interval=retention_interval,
            dcp_world_size=dcp_world_size,
            sync_load_budget_bytes=sync_load_budget_bytes,
            # Sized for the pipeline stage with the most bytes per token.
            kv_bytes_per_token=max(
                sum(
                    groups[g.group_id].page_size_bytes // g.tokens_per_block
                    for g in spec.config.groups
                )
                for groups in (
                    kv_cache_config.stage_groups(stage.layers)
                    for stage in kv_cache_config.pipeline_stages
                )
            ),
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            cache_hit_alignment_tokens=cache_hit_alignment,
            scheduler_block_size=scheduler_block_size,
            store_triggers=store_triggers,
        )


class _ChunkKeys(Sequence[OffloadKey]):
    __slots__ = ("hashes", "group_idx_bytes", "stride", "indices", "built")

    def __init__(
        self,
        hashes: Sequence[bytes],
        group_idx: int | bytes,
        stride: int,
        indices: range | None = None,
        built: dict[bytes, OffloadKey] | None = None,
    ):
        self.hashes = hashes
        self.group_idx_bytes = (
            group_idx
            if isinstance(group_idx, bytes)
            else group_idx.to_bytes(4, "big", signed=False)
        )
        self.stride = stride
        self.indices = indices
        # Keys built so far, shared by every slice of the sequence. Keyed by
        # hash, since a streaming turn can rewrite a suffix in place.
        self.built = {} if built is None else built

    def _range(self) -> range:
        if self.indices is not None:
            return self.indices
        return range(self.stride - 1, len(self.hashes), self.stride)

    def __len__(self) -> int:
        return len(self._range())

    def _key(self, i: int) -> OffloadKey:
        block_hash = self.hashes[i]
        key = self.built.get(block_hash)
        if key is None:
            key = OffloadKey(block_hash + self.group_idx_bytes)
            self.built[block_hash] = key
        return key

    def __iter__(self) -> Iterator[OffloadKey]:
        return (self._key(i) for i in self._range())

    @overload
    def __getitem__(self, idx: int) -> OffloadKey: ...
    @overload
    def __getitem__(self, idx: slice) -> "_ChunkKeys": ...

    def __getitem__(self, idx: int | slice) -> "OffloadKey | _ChunkKeys":
        index = self._range()[idx]
        if isinstance(index, range):
            return _ChunkKeys(
                self.hashes, self.group_idx_bytes, self.stride, index, self.built
            )
        return self._key(index)


class KeyBatch(NamedTuple):
    """Keys of one request and the end-token position of each."""

    keys: Sequence[OffloadKey]
    positions: Sequence[int]


class LoadPlanInputs(NamedTuple):
    """What a committed load plan was computed from; a change re-plans."""

    num_computed_tokens: int
    max_num_new_tokens: int | None
    max_load_tokens: int | None
    num_block_hashes: int
    # Catches hashes a streaming turn replaced without changing their count.
    last_block_hash: BlockHash | None


class CommittedLoadPlan(NamedTuple):
    """A committed load that waits for its keys to become readable."""

    keys: tuple[OffloadKey, ...]
    # Each key's end-token position, parallel to `keys`.
    positions: tuple[int, ...]
    inputs: LoadPlanInputs


@dataclass(slots=True)
class RequestGroupState:
    offload_keys: Sequence[OffloadKey]
    block_ids: list[int] = field(default_factory=list)
    # End (exclusive) of the chunks that the current complete-chunk lookup
    # confirmed as ready hits.
    lookup_hit_end_chunk_idx: int = 0
    # Leading chunks that can hold unwritten tokens, never stored under their keys.
    num_unwritten_chunks: int = 0


def _parse_tier_filter(raw: Any) -> TierFilter:
    """Parse raw kv_transfer_params tier matchers into a TierFilter."""
    if not isinstance(raw, list):
        logger.warning(
            "_parse_tier_filter: expected list, got %s; ignoring",
            type(raw).__name__,
        )
        return TierFilter.ALL
    matchers: list[TierMatcher] = []
    for entry in raw:
        if not isinstance(entry, dict):
            logger.warning("_parse_tier_filter: entry is not a dict; skipping")
            continue
        medium: Medium | None = None
        locality: Locality | None = None
        raw_medium = entry.get(MATCHER_MEDIUM_KEY)
        if raw_medium is not None:
            try:
                medium = Medium(raw_medium.upper())
            except (ValueError, AttributeError):
                logger.warning(
                    "_parse_tier_filter: unknown medium %r; skipping entry",
                    raw_medium,
                )
                continue
        raw_locality = entry.get(MATCHER_LOCALITY_KEY)
        if raw_locality is not None:
            try:
                locality = Locality(raw_locality.upper())
            except (ValueError, AttributeError):
                logger.warning(
                    "_parse_tier_filter: unknown locality %r; skipping entry",
                    raw_locality,
                )
                continue
        matchers.append(TierMatcher(medium=medium, locality=locality))
    if not matchers:
        if not raw:  # input was [] — user explicitly wants nothing
            return TierFilter(matchers=())
        # all entries were invalid — fall back to ALL
        return TierFilter.ALL
    return TierFilter(matchers=tuple(matchers))


def parse_load_tier_filter(params: dict[str, Any] | None) -> TierFilter:
    if params:
        raw = params.get(KV_LOAD_TIERS_KEY)
        if raw is not None:
            return _parse_tier_filter(raw)
    return TierFilter.ALL


@dataclass(slots=True)
class RequestOffloadState:
    config: SchedulerOffloadConfig
    req: Request
    offloading_context: RequestOffloadingContext
    load_tier_filter: TierFilter = field(init=False)
    group_states: tuple[RequestGroupState, ...] = field(init=False)
    # upper bound on tokens to load for this request; None means no cap
    max_load_tokens: int | None = None
    # Scheduler cap from the last get_num_new_matched_tokens() call. The
    # off-step re-run reuses it so it scans the same range as the poll.
    last_max_num_new_tokens: int | None = None
    # Commit policy of that call, which the off-step re-run follows.
    last_commit_readable_hits: bool = True
    # upper bound on tokens to offload for this request; None means no cap
    max_offload_tokens: int | None = None
    # number of hits in the GPU cache
    num_locally_computed_tokens: int = 0
    # Set while lookup is deferred or restarted, until the first scheduled step.
    admission_pending: bool = False
    # Offload tokens beyond the locally computed prefix that this admission's
    # own lookup confirmed readable from the offload tiers and Core adopted.
    # 0 when lookup missed (e.g. when this connector cannot read the
    # producer's tier) or Core refused the hit.
    num_offload_hit_tokens: int = 0
    # In-flight job IDs. Per the connector's invariant, at any given time
    # this contains either a single load job, or one or more store jobs.
    transfer_jobs: set[int] = field(default_factory=set)
    # (group_idx, block_id, boundary) sources captured by request_finished,
    # same shape as SchedulerOutput.boundary_state_offloads.
    finished_boundary_state_offloads: list[tuple[int, int, int]] = field(
        default_factory=list
    )
    # time.monotonic() of this request's first deferred offload lookup;
    # None once consumed (observed) or while no lookup is pending.
    deferred_lookup_start_time: float | None = None
    # Fine-grained token boundary selected beyond the last complete offload
    # chunk. It is consumed when the corresponding load is scheduled.
    partial_tail_boundary: int | None = None
    # The last walk's full-attention hit boundary, so a refused commit can
    # still pin the junction for the recompute.
    junction_boundary: int | None = None
    # An earlier connector may cover tokens between the GPU hit and this load.
    load_start_token: int | None = None
    # Loaded attention keys cover their token positions. Recurrent state
    # supports the whole reused external prefix.
    load_key_ranges: list[tuple[int, int, OffloadKey]] = field(default_factory=list)
    # True once on_request_finished has been signaled to the manager.
    finished_signaled: bool = False
    # A load for this request failed; all its later lookups, including after
    # preemption, skip the offloaded cache so a faulting load is not retried.
    load_failed: bool = False
    # Committed again instead of re-walked while its keys are pending and its
    # inputs hold; dropped once it is readable or the plan is released.
    committed_plan: CommittedLoadPlan | None = None
    # Sources returned by the commit, kept for
    # get_external_cache_hit_sources().
    load_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Context captured at request_finished() and reused by post-finish calls.
    finished_context: ReqContext | None = None
    # Positions of the partial-tail keys selected for a load or a store, without
    # those that end a chunk of their group.
    boundary_keys: dict[OffloadKey, int] = field(default_factory=dict)
    # How far the manager knows the request's keys: the number of block hashes,
    # the last of them, and the number of boundary keys.
    num_reported_hashes: int = 0
    last_reported_hash: BlockHash | None = None
    num_reported_boundary_keys: int = 0
    # Monotonic insertion order in scheduler._req_status so same-step
    # finalization preserves dict order without scanning all active requests.
    order: int = 0

    def __post_init__(self) -> None:
        hashes = self.req.block_hashes
        self.group_states = tuple(
            RequestGroupState(
                _ChunkKeys(hashes, group.group_idx, group.hashes_per_chunk)
            )
            for group in self.config.kv_group_configs
        )
        params = self.req.kv_transfer_params
        if not params:
            self.load_tier_filter = TierFilter.ALL
            return
        self.load_tier_filter = parse_load_tier_filter(params)

        # NOTE: This field is experimental and subject to change in the future.
        raw = params.get("max_load_tokens")
        if type(raw) is int and raw >= 0:
            self.max_load_tokens = raw
            logger.debug(
                "Request %s: max_load_tokens set to %d",
                self.req.request_id,
                raw,
            )
        elif raw is not None:
            logger.warning(
                "max_load_tokens must be a non-negative int, got %r; ignoring", raw
            )

        # NOTE: This field is experimental and subject to change in the future.
        max_offload_tokens = get_max_offload_tokens(params)
        if max_offload_tokens is not None:
            self.max_offload_tokens = max_offload_tokens
            logger.debug(
                "Request %s: max_offload_tokens set to %d",
                self.req.request_id,
                self.max_offload_tokens,
            )

    def freeze_context(self) -> None:
        self.finished_context = self.make_req_context()

    def load_plan_inputs(self, max_num_new_tokens: int | None) -> LoadPlanInputs:
        hashes = self.req.block_hashes
        return LoadPlanInputs(
            num_computed_tokens=self.num_locally_computed_tokens,
            max_num_new_tokens=max_num_new_tokens,
            max_load_tokens=self.max_load_tokens,
            num_block_hashes=len(hashes),
            last_block_hash=hashes[-1] if hashes else None,
        )

    def make_req_context(
        self, load_tier_filter: TierFilter | None = None
    ) -> ReqContext:
        """Build the request's context; `load_tier_filter`, if given, replaces
        the request's own for this call."""
        if self.finished_context is not None:
            return self.finished_context
        req = self.req
        return ReqContext(
            req_id=req.request_id,
            kv_transfer_params=req.kv_transfer_params,
            kv_hints=req.kv_hints,
            session_id=req.session_id,
            load_tier_filter=(
                self.load_tier_filter if load_tier_filter is None else load_tier_filter
            ),
            num_computed_tokens=req.num_computed_tokens,
            num_in_flight_tokens=req.num_in_flight_tokens,
            num_prompt_tokens=req.num_prompt_tokens,
            num_tokens=req.num_tokens,
        )

    def update_block_id_groups(
        self, new_block_id_groups: tuple[list[int], ...] | None
    ) -> None:
        if new_block_id_groups is None:
            return

        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            group_state.block_ids.extend(new_block_id_groups[group_config.group_idx])

    def storable_chunks(
        self,
        group_config: "GroupOffloadConfig",
        group_state: RequestGroupState,
        num_offloadable_tokens: int,
    ) -> int:
        """Number of allocated and keyed leading chunks eligible for store."""
        num_chunks = num_offloadable_tokens // group_config.tokens_per_chunk
        num_allocated_chunks = (
            len(group_state.block_ids) // self.config.blocks_per_chunk
        )
        offload_keys = group_state.offload_keys
        if type(offload_keys) is _ChunkKeys and offload_keys.indices is None:
            num_keyed_chunks = len(offload_keys.hashes) // offload_keys.stride
        else:
            num_keyed_chunks = len(offload_keys)
        if num_allocated_chunks < num_chunks:
            num_chunks = num_allocated_chunks
        if num_keyed_chunks < num_chunks:
            return num_keyed_chunks
        return num_chunks

    @property
    def offload_token_limit(self) -> int | None:
        """Tokens at or past this position are never offloaded."""
        max_offload = self.max_offload_tokens
        if not self.config.offload_prompt_only:
            return max_offload
        prompt_tokens = self.req.num_prompt_tokens
        if max_offload is None or prompt_tokens < max_offload:
            return prompt_tokens
        return max_offload

    def num_offloadable_tokens(self, num_computed_tokens: int) -> int:
        # Only hashed tokens can be keyed; lookahead hashes lag the tokens.
        req = self.req
        config = self.config
        num = num_computed_tokens
        req_tokens = req.num_tokens
        if req_tokens < num:
            num = req_tokens
        hashed_tokens = len(req.block_hashes) * config.tokens_per_hash
        if hashed_tokens < num:
            num = hashed_tokens
        if config.offload_prompt_only:
            prompt_tokens = req.num_prompt_tokens
            if prompt_tokens < num:
                num = prompt_tokens
        max_offload = self.max_offload_tokens
        if max_offload is not None and max_offload < num:
            return max_offload
        return num

    def boundary_key(self, group_idx: int, boundary_tokens: int) -> OffloadKey:
        hash_idx = boundary_tokens // self.config.tokens_per_hash - 1
        return make_offload_key(self.req.block_hashes[hash_idx], group_idx)

    def register_boundary_key(
        self, group_config: GroupOffloadConfig, boundary_tokens: int
    ) -> OffloadKey:
        """Build a partial-tail key and record it for `take_unreported_keys()`."""
        key = self.boundary_key(group_config.group_idx, boundary_tokens)
        # The hash cursor reports a key that ends one of the group's chunks.
        if boundary_tokens % group_config.tokens_per_chunk != 0:
            self.boundary_keys[key] = boundary_tokens
        return key

    def take_unreported_keys(self) -> list[KeyBatch]:
        """Return the keys the request gained since the last call, in one batch
        per group and one for the partial tails."""
        batches: list[KeyBatch] = []
        hashes = self.req.block_hashes
        start, stop = self.num_reported_hashes, len(hashes)
        if start and (start > stop or hashes[start - 1] != self.last_reported_hash):
            # A streaming turn replaced hashes. They are chained, so an
            # unchanged last hash means an unchanged prefix.
            start = 0
        if start < stop:
            self.num_reported_hashes = stop
            self.last_reported_hash = hashes[stop - 1]
            for group_config, group_state in zip(
                self.config.kv_group_configs, self.group_states
            ):
                first = start // group_config.hashes_per_chunk
                last = stop // group_config.hashes_per_chunk
                stride = group_config.tokens_per_chunk
                if first < last:
                    batches.append(
                        KeyBatch(
                            group_state.offload_keys[first:last],
                            range((first + 1) * stride, (last + 1) * stride, stride),
                        )
                    )
        num_reported = self.num_reported_boundary_keys
        if len(self.boundary_keys) > num_reported:
            tails = list(islice(self.boundary_keys.items(), num_reported, None))
            batches.append(
                KeyBatch([key for key, _ in tails], [pos for _, pos in tails])
            )
            self.num_reported_boundary_keys = len(self.boundary_keys)
        return batches
