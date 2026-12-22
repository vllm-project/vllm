# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, overload

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventGroupSpec,
    get_offloading_event_group_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    is_mamba_prefix_caching_group,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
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
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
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

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]:
        return self.manager_config.manager_cls

    def num_load_blocks(self, local_tokens: int, end: int) -> int:
        # Allocation skips whole blocks, even within an offloaded chunk.
        params = self.manager_config.params
        if isinstance(params, SlidingWindowManager.Params):
            reach = self.manager_cls.sliding_window_reach(self.manager_config)
            local_tokens = max(local_tokens, end - reach)
        elif isinstance(params, ChunkedLocalAttentionManager.Params):
            local_tokens = max(local_tokens, end - end % params.attention_chunk_size)
        return cdiv(end, self.tokens_per_block) - local_tokens // self.tokens_per_block

    def load_window_size_in_chunks(self, num_tokens: int) -> int | None:
        window = self.sliding_window_size_in_chunks
        config = self.manager_config
        if isinstance(config.params, SlidingWindowManager.Params):
            assert window is not None
            # Lookup rounds the right edge up, but allocation retains the
            # window ending at the actual hit boundary, possibly one chunk left.
            right_padding = -num_tokens % self.tokens_per_chunk
            window = max(
                window,
                cdiv(
                    self.manager_cls.sliding_window_reach(config) + right_padding,
                    self.tokens_per_chunk,
                ),
            )
        return window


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
    # Per pipeline stage, in offloaded group order. Only needed for windowed hits.
    load_block_bytes: tuple[tuple[int, ...], ...] = ()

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

        kv_group_configs_list: list[GroupOffloadConfig] = []
        for group in spec.config.groups:
            group_id = group.group_id
            tokens_per_block = group.tokens_per_block
            kv_cache_group = kv_cache_config.kv_cache_groups[group_id]
            kv_group_configs_list.append(
                GroupOffloadConfig(
                    group_idx=group_id,
                    tokens_per_block=tokens_per_block,
                    tokens_per_chunk=tokens_per_block * spec.blocks_per_chunk,
                    hashes_per_chunk=(
                        (tokens_per_block * spec.blocks_per_chunk)
                        // spec.tokens_per_hash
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
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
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
                    config.requires_cow_source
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
        sync_load_budget_bytes = int(spec.extra_config.get("sync_load_budget_bytes", 0))
        if sync_load_budget_bytes and has_partial_recurrent_group:
            # Sync loads are not yet ordered before the Mamba state pre-copy (#70632).
            logger.warning_once(
                "sync_load_budget_bytes=%d is not supported for models with "
                "Mamba layers yet; loading CPU hits asynchronously instead.",
                sync_load_budget_bytes,
            )
            sync_load_budget_bytes = 0

        load_block_bytes = []
        if sync_load_budget_bytes and any(
            g.sliding_window_size_in_chunks is not None for g in kv_group_configs
        ):
            layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
            for stage in kv_cache_config.pipeline_stages:
                groups = kv_cache_config.stage_groups(stage.layers)
                selected = [groups[g.group_idx] for g in kv_group_configs]
                # The worker copies the entire slot for packed pages, but
                # only the unpadded payload for per-layer transfers.
                packed = layout.is_block_outermost and (
                    any(len(g.kv_cache_specs) > 1 for g in selected)
                    or len({g.page_size_bytes for g in selected if g.kv_cache_specs})
                    > 1
                )
                load_block_bytes.append(
                    tuple(
                        stage.bytes_per_block
                        if packed
                        else sum(
                            s.unpadded_page_size_bytes
                            for s in g.kv_cache_specs.values()
                        )
                        for g in selected
                    )
                )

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
            load_block_bytes=tuple(load_block_bytes),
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
    def __init__(
        self,
        hashes: Sequence[bytes],
        group_idx: int,
        stride: int,
        indices: range | None = None,
        remember_positions: tuple[dict[OffloadKey, int], int] | None = None,
    ):
        self.remember_positions = remember_positions
        self.hashes = hashes
        self.group_idx = group_idx
        self.stride = stride
        self.indices = indices

    def _range(self) -> range:
        if self.indices is not None:
            return self.indices
        return range(self.stride - 1, len(self.hashes), self.stride)

    def __len__(self) -> int:
        return len(self._range())

    def __iter__(self) -> Iterator[OffloadKey]:
        indices = self._range()
        if self.remember_positions is None:
            return (make_offload_key(self.hashes[i], self.group_idx) for i in indices)
        return (self[i] for i in range(len(indices)))

    @overload
    def __getitem__(self, idx: int) -> OffloadKey: ...
    @overload
    def __getitem__(self, idx: slice) -> "_ChunkKeys": ...

    def __getitem__(self, idx: int | slice) -> "OffloadKey | _ChunkKeys":
        index = self._range()[idx]
        if isinstance(index, range):
            return _ChunkKeys(
                self.hashes, self.group_idx, self.stride, index, self.remember_positions
            )
        key = make_offload_key(self.hashes[index], self.group_idx)
        if self.remember_positions is not None:
            positions, tokens_per_hash = self.remember_positions
            positions[key] = (index + 1) * tokens_per_hash
        return key


class _RequestKeyIndex:
    """Positions of one request's chunk keys, derived from its block hashes on
    demand and shared by every ReqContext built for the request."""

    __slots__ = (
        "config",
        "hashes",
        "groups",
        "positions",
        "hash_indices",
        "indexed_hash_count",
        "enumerated_hash_count",
    )

    def __init__(self, config: "SchedulerOffloadConfig", hashes: Sequence[bytes]):
        self.config = config
        self.hashes = hashes
        self.groups = {group.group_idx: group for group in config.kv_group_configs}
        self.positions: dict[OffloadKey, int] = {}
        self.hash_indices: dict[bytes, int] = {}
        self.indexed_hash_count = 0
        self.enumerated_hash_count = 0

    def _update_hash_index(self) -> None:
        hashes = self.hashes
        stop = len(hashes)
        last = self.indexed_hash_count - 1
        # A change to the last indexed chained hash invalidates the prefix.
        if last >= 0 and (last >= stop or self.hash_indices.get(hashes[last]) != last):
            self.hash_indices.clear()
            self.enumerated_hash_count = 0
            self.indexed_hash_count = 0
        if self.indexed_hash_count < stop:
            self.hash_indices.update(
                (hashes[i], i) for i in range(self.indexed_hash_count, stop)
            )
            self.indexed_hash_count = stop

    def get_position(self, key: OffloadKey) -> int | None:
        position = self.positions.get(key)
        if position is not None:
            return position
        group = self.groups.get(get_offload_group_idx(key))
        if group is not None:
            self._update_hash_index()
            idx = self.hash_indices.get(get_offload_block_hash(key))
            if idx is not None and (idx + 1) % group.hashes_per_chunk == 0:
                return (idx + 1) * self.config.tokens_per_hash
        return None

    def get_prefix_keys(self, end_token: int | None) -> list[OffloadKey]:
        # KVCR needs earlier resident keys even when only the tail transferred.
        self._update_hash_index()
        start = self.enumerated_hash_count
        stop = len(self.hashes)
        config = self.config
        if end_token is not None:
            stop = min(stop, end_token // config.tokens_per_hash)
        if start < stop:
            for group in config.kv_group_configs:
                stride = group.hashes_per_chunk
                first = (start // stride + 1) * stride - 1
                for i in range(first, stop, stride):
                    key = make_offload_key(self.hashes[i], group.group_idx)
                    self.positions[key] = (i + 1) * config.tokens_per_hash
            self.enumerated_hash_count = stop
        positions = self.positions
        keys = (
            key
            for key, position in positions.items()
            if end_token is None or position <= end_token
        )
        return sorted(keys, key=positions.__getitem__)


@dataclass(frozen=True, slots=True)
class _VllmReqContext(ReqContext):
    _key_index: _RequestKeyIndex = field(kw_only=True, repr=False, compare=False)

    def get_offload_key_position(self, key: OffloadKey) -> int | None:
        return self._key_index.get_position(key)

    def get_prefix_keys(self, end_token: int | None) -> Sequence[OffloadKey]:
        return self._key_index.get_prefix_keys(end_token)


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
    # Number of offloaded chunks hit (including GPU prefix cache)
    # when the request first started
    num_hit_chunks: int = 0
    # End (exclusive) of the chunks that the current complete-chunk lookup
    # confirmed as ready hits.
    lookup_hit_end_chunk_idx: int = 0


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
    # upper bound on tokens to offload for this request; None means no cap
    max_offload_tokens: int | None = None
    # number of hits in the GPU cache
    num_locally_computed_tokens: int = 0
    # Offload tokens beyond the locally computed prefix that this admission's
    # own lookup confirmed readable from the offload tiers. 0 when lookup
    # missed (e.g. when this connector cannot read the producer's tier).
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
    # Loaded attention keys cover their token positions. Recurrent state
    # supports the whole reused external prefix.
    load_key_ranges: list[tuple[int, int, OffloadKey]] = field(default_factory=list)
    # True once on_request_finished has been signaled to the manager.
    finished_signaled: bool = False
    # A load for this request failed; all its later lookups, including after
    # preemption, skip the offloaded cache so a faulting load is not retried.
    load_failed: bool = False
    # Committed again instead of re-walked while its inputs hold; dropped once
    # the load is prepared or the plan is released.
    committed_plan: CommittedLoadPlan | None = None
    # Sources returned by the commit, kept for
    # get_external_cache_hit_sources().
    load_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Context captured at request_finished() and reused by post-finish calls.
    finished_context: ReqContext | None = None
    key_index: _RequestKeyIndex = field(init=False)

    def __post_init__(self) -> None:
        hashes = self.req.block_hashes
        tokens_per_hash = self.config.tokens_per_hash
        self.key_index = _RequestKeyIndex(self.config, hashes)
        # A streaming turn can replace hashes while managers still hold earlier keys.
        remember_positions = (
            (self.key_index.positions, tokens_per_hash) if self.req.resumable else None
        )
        self.group_states = tuple(
            RequestGroupState(
                _ChunkKeys(
                    hashes,
                    group.group_idx,
                    group.hashes_per_chunk,
                    remember_positions=remember_positions,
                )
            )
            for group in self.config.kv_group_configs
        )
        params = self.req.kv_transfer_params
        self.load_tier_filter = parse_load_tier_filter(params)

        # NOTE: This field is experimental and subject to change in the future.
        raw = params.get("max_load_tokens") if params else None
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
        if load_tier_filter is None:
            load_tier_filter = self.load_tier_filter
        return _VllmReqContext(
            req_id=self.req.request_id,
            kv_transfer_params=self.req.kv_transfer_params,
            kv_hints=self.req.kv_hints,
            session_id=self.req.session_id,
            load_tier_filter=load_tier_filter,
            num_computed_tokens=self.req.num_computed_tokens,
            num_in_flight_tokens=self.req.num_in_flight_tokens,
            num_prompt_tokens=self.req.num_prompt_tokens,
            num_tokens=self.req.num_tokens,
            _key_index=self.key_index,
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
        num_keyed_chunks = len(group_state.offload_keys)
        return min(num_chunks, num_allocated_chunks, num_keyed_chunks)

    @property
    def offload_token_limit(self) -> int | None:
        """Tokens at or past this position are never offloaded."""
        limits = [self.max_offload_tokens]
        if self.config.offload_prompt_only:
            limits.append(self.req.num_prompt_tokens)
        return min((n for n in limits if n is not None), default=None)

    def num_offloadable_tokens(self, num_computed_tokens: int) -> int:
        # Only hashed tokens can be keyed; lookahead hashes lag the tokens.
        num = min(
            num_computed_tokens,
            self.req.num_tokens,
            len(self.req.block_hashes) * self.config.tokens_per_hash,
        )
        limit = self.offload_token_limit
        return num if limit is None else min(num, limit)

    def register_boundary_key(self, group_idx: int, boundary_tokens: int) -> OffloadKey:
        hash_idx = boundary_tokens // self.config.tokens_per_hash - 1
        key = make_offload_key(self.req.block_hashes[hash_idx], group_idx)
        self.key_index.positions[key] = boundary_tokens
        return key

    def update_num_hit_chunks(self, num_cached_tokens: int) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            group_state.num_hit_chunks = (
                num_cached_tokens // group_config.tokens_per_chunk
            )
