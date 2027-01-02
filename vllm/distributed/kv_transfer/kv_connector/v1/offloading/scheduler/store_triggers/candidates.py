# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    GroupOffloadConfig,
    RequestGroupState,
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.base import (  # noqa: E501
    StoreJobSink,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    SupportsChunkSelection,
)
from vllm.v1.request import Request, RequestStatus


class KeyChunk(NamedTuple):
    """The chunk that a candidate key identifies."""

    # index into StoreCandidates.group_ranges
    config_group_idx: int
    chunk_idx: int


class StoreCandidates(NamedTuple):
    """The computed chunks of a request that a trigger can store."""

    keys: list[OffloadKey]
    positions: list[int]
    # the chunk of each key
    key_chunks: list[KeyChunk]
    # One (start, end) per group, even when it offers no keys. The handler
    # advances its cursor to end after applying any retry cuts.
    group_ranges: list[tuple[int, int]]


def select_store_candidates(
    config: SchedulerOffloadConfig,
    scheduler_output: SchedulerOutput,
    req_status: RequestOffloadState,
    start_chunk_idxs: Sequence[int],
    *,
    num_hit_tokens: int | None = None,
) -> StoreCandidates | None:
    """Select the computed chunks of a request, from the given chunk of each group.

    Args:
        config: the scheduler offloading config.
        scheduler_output: the output of the current scheduler step.
        req_status: the request.
        start_chunk_idxs: for each group, the first chunk that the trigger did
            not store yet.
        num_hit_tokens: select only chunks of this cache hit, if given.

    Returns:
        Return None only for a running request when no group can advance.
        Otherwise return the reachable chunks and each group's range. A drain
        needs the ranges to report dropped chunks even when no keys remain.

    """
    blocks_per_chunk = config.blocks_per_chunk
    req = req_status.req
    finished = req.is_finished()
    # ON_HIT can drain after finish, but only within the original hit.
    revisit_tail = finished and num_hit_tokens is None

    if num_hit_tokens is not None:
        # A preempted request has no computed tokens, and its block ids are stale.
        num_tokens_after_batch = min(num_hit_tokens, req.num_computed_tokens)
    elif req.status is RequestStatus.FINISHED_ABORTED:
        num_tokens_after_batch = req.num_computed_tokens
    elif finished:
        num_tokens_after_batch = _committed_num_tokens(req)
    else:
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req.request_id]
        num_tokens_after_batch = req.num_computed_tokens + num_scheduled_tokens

    num_offloadable_tokens = req_status.num_offloadable_tokens(num_tokens_after_batch)
    # At finish, a sliding-window group can revisit an earlier tail.
    if not finished and all(
        start >= req_status.storable_chunks(group, state, num_offloadable_tokens)
        for group, state, start in zip(
            config.kv_group_configs, req_status.group_states, start_chunk_idxs
        )
    ):
        return None

    prompt_offloadable_tokens = req_status.num_offloadable_tokens(req.num_prompt_tokens)

    # Filter out chunks skipped due to sliding window attention / SSM
    # or unreachable by the load path's alignment constraints.
    new_offload_keys: list[OffloadKey] = []
    positions: list[int] = []
    new_offload_key_chunks: list[KeyChunk] = []
    group_store_ranges: list[tuple[int, int]] = []

    reachable_boundaries = store_boundaries(config, req)
    if num_hit_tokens is not None:
        reachable_boundaries += (num_hit_tokens,)

    for config_group_idx, (group_config, group_state, stored_chunk_idx) in enumerate(
        zip(config.kv_group_configs, req_status.group_states, start_chunk_idxs)
    ):
        num_chunks = req_status.storable_chunks(
            group_config, group_state, num_offloadable_tokens
        )

        # Only a finished request can revisit chunks below the cursor.
        if not finished and num_chunks <= stored_chunk_idx:
            group_store_ranges.append((stored_chunk_idx, num_chunks))
            continue

        start_chunk_idx = stored_chunk_idx
        prompt_horizon_chunks = (
            prompt_offloadable_tokens // group_config.tokens_per_chunk
        )
        decode_tail = None
        if revisit_tail and config.retention_interval == 0:
            decode_tail = _decode_window(config, req_status, config_group_idx)
            if decode_tail is not None:
                start_chunk_idx = min(start_chunk_idx, decode_tail.start)
        if config.retention_interval is not None:
            store_horizon_chunks = None
        elif num_hit_tokens is not None or finished:
            store_horizon_chunks = num_chunks
        elif num_chunks <= prompt_horizon_chunks:
            store_horizon_chunks = prompt_horizon_chunks
        else:
            # An active decode frontier is not a final request
            # boundary. Only fixed alignment tails are reachable.
            store_horizon_chunks = None
        if (
            revisit_tail
            and config.retention_interval is None
            and num_chunks != prompt_horizon_chunks
        ):
            alignment = _final_swa_alignment_blocks(config, group_config)
            if alignment is not None:
                start_chunk_idx = min(
                    start_chunk_idx,
                    _segment_start_chunk(blocks_per_chunk, alignment, num_chunks),
                )
        group_store_ranges.append((start_chunk_idx, num_chunks))

        if group_config.requires_cow_source or num_chunks <= start_chunk_idx:
            continue

        prompt_horizon_block_mask: list[bool] | None = None
        if start_chunk_idx < stored_chunk_idx:
            prompt_horizon_block_mask = _reachable_store_block_mask(
                config=config,
                group_config=group_config,
                start_chunk_idx=start_chunk_idx,
                end_chunk_idx=num_chunks,
                final_segment_end_chunk_idx=prompt_horizon_chunks,
                reachable_boundaries=reachable_boundaries,
            )

        for abs_chunk_idx in iter_store_chunks(
            config,
            group_config,
            group_state,
            start_chunk_idx,
            num_chunks,
            final_segment_end_chunk_idx=store_horizon_chunks,
            reachable_boundaries=reachable_boundaries,
            decode_tail=decode_tail,
        ):
            if abs_chunk_idx < stored_chunk_idx:
                key_idx = abs_chunk_idx - start_chunk_idx
                if prompt_horizon_block_mask is None or any(
                    prompt_horizon_block_mask[key_idx * blocks_per_chunk + b]
                    for b in range(blocks_per_chunk)
                ):
                    continue
            new_offload_keys.append(group_state.offload_keys[abs_chunk_idx])
            positions.append((abs_chunk_idx + 1) * group_config.tokens_per_chunk)
            new_offload_key_chunks.append(KeyChunk(config_group_idx, abs_chunk_idx))

    return StoreCandidates(
        new_offload_keys,
        positions,
        new_offload_key_chunks,
        group_store_ranges,
    )


@dataclass(slots=True)
class _StoreBucket:
    chunks: list[list[tuple[int, OffloadKey]]]
    positions: dict[OffloadKey, int]
    spec_indices: list[int]

    @classmethod
    def empty(cls, num_groups: int) -> "_StoreBucket":
        return cls(
            chunks=[[] for _ in range(num_groups)],
            positions={},
            spec_indices=[],
        )


def _emit_store_job(
    config: SchedulerOffloadConfig,
    events_tracker: OffloadingEventsTracker,
    req_status: RequestOffloadState,
    store_chunks: Sequence[Sequence[tuple[int, OffloadKey]]],
    positions: Mapping[OffloadKey, int],
    dst_spec: LoadStoreSpec,
    sink: StoreJobSink,
) -> None:
    """Build the GPU spec and fencing lists for one job and add it to the sink."""
    req = req_status.req
    blocks_per_chunk = config.blocks_per_chunk
    group_sizes: list[int] = []
    block_indices: list[int] = []
    src_block_ids: list[int] = []
    fenced_block_ids: list[int] = []
    deferred_fence_block_ids: list[int] = []

    for group_config, group_state, chunks in zip(
        config.kv_group_configs,
        req_status.group_states,
        store_chunks,
    ):
        fence_now = group_config.frees_running_blocks
        block_ids = group_state.block_ids
        num_group_blocks = 0
        start_gpu_block_idx: int | None = None
        for chunk_idx, offload_key in chunks:
            gpu_block_idx = chunk_idx * blocks_per_chunk
            if start_gpu_block_idx is None:
                start_gpu_block_idx = gpu_block_idx
            live_suffix_start = 0
            for i in range(blocks_per_chunk):
                block_id = block_ids[gpu_block_idx + i]
                # Keep null pages inside the chunk as placeholders so
                # later blocks retain their logical offsets in the CPU
                # chunk. The null GPU block is zeroed and can be copied
                # safely; it must not be fenced as a live allocation.
                src_block_ids.append(block_id)
                num_group_blocks += 1
                if block_id == 0:
                    live_suffix_start = i + 1
                    continue
                if fence_now:
                    fenced_block_ids.append(block_id)
                else:
                    deferred_fence_block_ids.append(block_id)
            events_tracker.record_store(
                req, group_config, chunk_idx, offload_key, live_suffix_start
            )

        group_sizes.append(num_group_blocks)
        block_indices.append(start_gpu_block_idx or 0)

    sink.add_job(
        req.request_id,
        positions,
        GPULoadStoreSpec(
            src_block_ids,
            group_sizes=group_sizes,
            block_indices=block_indices,
        ),
        dst_spec,
        fenced_block_ids=fenced_block_ids or None,
        deferred_fence_block_ids=deferred_fence_block_ids or None,
    )


def add_store_job(
    config: SchedulerOffloadConfig,
    events_tracker: OffloadingEventsTracker,
    req_status: RequestOffloadState,
    offered_keys: Sequence[OffloadKey],
    offered_positions: Sequence[int],
    offered_chunks: Sequence[KeyChunk],
    store_output: PrepareStoreOutput,
    sink: StoreJobSink,
    *,
    write_candidate_block_ids: AbstractSet[int] = frozenset(),
) -> None:
    """Build GPU spec(s) and fencing lists for accepted keys and add job(s).

    When `write_candidate_block_ids` is non-empty and `store_output.store_spec`
    implements `SupportsChunkSelection`, accepted chunks whose source GPU
    blocks intersect `write_candidate_block_ids` are emitted in a separate job
    from untouched chunks so only conflicting chunks need an immediate flush.
    """
    # The manager can accept a subset. Keep its order and deduplicate keys.
    offered = {
        key: (pos, chunk)
        for key, pos, chunk in zip(
            offered_keys, offered_positions, offered_chunks, strict=True
        )
    }
    can_split = bool(
        write_candidate_block_ids
        and isinstance(store_output.store_spec, SupportsChunkSelection)
    )
    num_groups = len(config.kv_group_configs)
    blocks_per_chunk = config.blocks_per_chunk
    bg = _StoreBucket.empty(num_groups)
    urgent = _StoreBucket.empty(num_groups) if can_split else None

    for spec_idx, key in enumerate(store_output.keys_to_store):
        if key in bg.positions or (urgent is not None and key in urgent.positions):
            continue
        pos, (group_idx, chunk_idx) = offered[key]
        bucket = bg
        if urgent is not None:
            block_ids = req_status.group_states[group_idx].block_ids
            start = chunk_idx * blocks_per_chunk
            if any(
                bid != 0 and bid in write_candidate_block_ids
                for bid in block_ids[start : start + blocks_per_chunk]
            ):
                bucket = urgent
        bucket.chunks[group_idx].append((chunk_idx, key))
        bucket.positions[key] = pos
        bucket.spec_indices.append(spec_idx)

    if urgent is not None and urgent.positions and bg.positions:
        store_spec = store_output.store_spec
        assert isinstance(store_spec, SupportsChunkSelection)
        for bucket in (urgent, bg):
            _emit_store_job(
                config,
                events_tracker,
                req_status,
                bucket.chunks,
                bucket.positions,
                store_spec.select_chunks(bucket.spec_indices),
                sink,
            )
        return

    only = urgent if urgent is not None and urgent.positions else bg
    _emit_store_job(
        config,
        events_tracker,
        req_status,
        only.chunks,
        only.positions,
        store_output.store_spec,
        sink,
    )


def store_boundaries(
    config: SchedulerOffloadConfig,
    req: Request,
    *,
    resume_tokens: int = 0,
) -> tuple[int, ...]:
    """Prompt replay and optional decode resume points for sparse retention."""
    if config.retention_interval is None:
        return ()
    boundaries: tuple[int, ...] = replay_boundaries(
        req.num_prompt_tokens,
        num_hash_lookahead_tokens=config.num_hash_lookahead_tokens,
    )
    if req.shared_prefix_boundary:
        boundaries += (req.shared_prefix_boundary,)
    if resume_tokens > req.num_prompt_tokens:
        boundaries += (resume_tokens,)
    return boundaries


def window_is_masked(
    config: SchedulerOffloadConfig,
    group_config: GroupOffloadConfig,
    hit_tokens: int,
    num_request_tokens: int,
    num_chunks: int,
    reachable_boundaries: tuple[int, ...],
) -> bool:
    """Whether the store mask excludes a chunk needed to load this window."""
    start = group_config.load_start_chunk(hit_tokens, num_request_tokens)
    end = cdiv(hit_tokens, group_config.tokens_per_chunk)
    if start >= end:
        return False
    mask = _reachable_store_block_mask(
        config,
        group_config,
        start_chunk_idx=start,
        end_chunk_idx=end,
        final_segment_end_chunk_idx=(
            num_chunks if config.retention_interval is None else None
        ),
        reachable_boundaries=reachable_boundaries,
    )
    if mask is None:
        return False
    # As in iter_store_chunks, one reachable block keeps the whole chunk.
    step = config.blocks_per_chunk
    if step == 1:
        return not all(mask)
    return any(
        not any(mask[i + b] for b in range(step)) for i in range(0, len(mask), step)
    )


def _find_null(block_ids: list[int], start: int, end: int) -> int:
    try:
        return block_ids.index(0, start, end)
    except ValueError:
        return end


def iter_store_chunks(
    config: SchedulerOffloadConfig,
    group_config: GroupOffloadConfig,
    group_state: RequestGroupState,
    start_chunk_idx: int,
    end_chunk_idx: int,
    *,
    final_segment_end_chunk_idx: int | None,
    reachable_boundaries: tuple[int, ...],
    decode_tail: range | None = None,
) -> Iterator[int]:
    """Yield chunks with live blocks at every position the load path can read."""
    blocks_per_chunk = config.blocks_per_chunk
    block_ids = group_state.block_ids
    assert end_chunk_idx * blocks_per_chunk <= len(block_ids)
    block_mask = _reachable_store_block_mask(
        config=config,
        group_config=group_config,
        start_chunk_idx=start_chunk_idx,
        end_chunk_idx=end_chunk_idx,
        final_segment_end_chunk_idx=final_segment_end_chunk_idx,
        reachable_boundaries=reachable_boundaries,
    )

    if block_mask is None:
        end = end_chunk_idx * blocks_per_chunk
        next_null = _find_null(block_ids, start_chunk_idx * blocks_per_chunk, end)
        for chunk_idx in range(start_chunk_idx, end_chunk_idx):
            chunk_end = (chunk_idx + 1) * blocks_per_chunk
            if next_null >= chunk_end:
                yield chunk_idx
            else:
                next_null = _find_null(block_ids, chunk_end, end)
        return

    if block_mask is not None and decode_tail:
        # A replicated SWA group uses its own block span. Passing a token
        # boundary through the global DCP multiplier would mark the wrong blocks.
        for idx in decode_tail:
            block_mask[idx - start_chunk_idx] = True

    # Leading nulls are safe only outside both the store mask and the reader's suffix.
    required_from = max(0, blocks_per_chunk - group_config.required_suffix_blocks)
    for chunk_idx in range(start_chunk_idx, end_chunk_idx):
        start = chunk_idx * blocks_per_chunk
        if block_ids[start + blocks_per_chunk - 1] == 0:
            continue
        offset = (chunk_idx - start_chunk_idx) * blocks_per_chunk
        if block_mask is not None and not any(
            block_mask[offset + b] for b in range(blocks_per_chunk)
        ):
            continue
        if any(
            block_ids[start + b] == 0
            and (block_mask is None or b >= required_from or block_mask[offset + b])
            for b in range(blocks_per_chunk)
        ):
            continue
        yield chunk_idx


def _reachable_store_block_mask(
    config: SchedulerOffloadConfig,
    group_config: GroupOffloadConfig,
    start_chunk_idx: int,
    end_chunk_idx: int,
    final_segment_end_chunk_idx: int | None,
    reachable_boundaries: tuple[int, ...],
) -> list[bool] | None:
    """Build the block mask for a range of candidate offload chunks."""
    blocks_per_chunk = config.blocks_per_chunk
    manager_config = group_config.manager_config
    if (
        isinstance(manager_config.params, SlidingWindowManager.Params)
        and manager_config.params.extra_retained_tokens
    ):
        # Offload restores all allocated history, including MTP re-prefill
        # tokens. Widen only the store mask, not the model's attention window.
        manager_config = manager_config.replace_params(
            sliding_window=(
                manager_config.params.sliding_window
                + manager_config.params.extra_retained_tokens
            ),
            extra_retained_tokens=0,
        )
    return group_config.manager_cls.reachable_block_mask(
        start_block=start_chunk_idx * blocks_per_chunk,
        end_block=end_chunk_idx * blocks_per_chunk,
        alignment_tokens=config.alignment_tokens,
        block_size=group_config.block_size,
        manager_config=manager_config,
        retention_interval=config.retention_interval,
        reachable_boundaries=reachable_boundaries,
        dcp_world_size=config.dcp_world_size,
        final_segment_end_block=(
            final_segment_end_chunk_idx * blocks_per_chunk
            if final_segment_end_chunk_idx is not None
            else None
        ),
    )


def decode_alignment(
    config: SchedulerOffloadConfig, group: GroupOffloadConfig
) -> int | None:
    """Alignment in chunks for groups that can store a decode window."""
    if (
        config.retention_interval != 0
        or config.offload_prompt_only
        or config.blocks_per_chunk != 1
        or group.manager_cls not in (SlidingWindowManager, SparseSlidingWindowManager)
    ):
        return None
    return _final_swa_alignment_blocks(config, group)


def _decode_window_end(
    req_status: RequestOffloadState, group_idx: int, alignment: int
) -> int:
    """Watch the first window even when lookahead delays its last hash."""
    req = req_status.req
    group = req_status.config.kv_group_configs[group_idx]
    limit = min(req.num_computed_tokens - req.num_in_flight_tokens, req.num_tokens - 1)
    if req_status.max_offload_tokens is not None:
        limit = min(limit, req_status.max_offload_tokens)
    chunks = req_status.storable_chunks(
        group, req_status.group_states[group_idx], limit
    )
    end = chunks - chunks % alignment
    if end <= 0 and req.status is RequestStatus.RUNNING:
        return alignment if limit >= alignment * group.tokens_per_chunk else 0
    return end


def _decode_window(
    config: SchedulerOffloadConfig, req_status: RequestOffloadState, group_idx: int
) -> range | None:
    """The complete window a finished request can store."""
    group = config.kv_group_configs[group_idx]
    alignment = decode_alignment(config, group)
    req = req_status.req
    if alignment is None or req.resumable:
        return None
    if req.status not in (
        RequestStatus.FINISHED_STOPPED,
        RequestStatus.FINISHED_LENGTH_CAPPED,
        RequestStatus.FINISHED_REPETITION,
        # The output processor reports stop strings to Core as aborts.
        RequestStatus.FINISHED_ABORTED,
    ):
        return None
    end = _decode_window_end(req_status, group_idx, alignment)
    if end * group.tokens_per_chunk <= req.num_prompt_tokens:
        return None
    state = req_status.group_states[group_idx]
    # An aligned hit has no right padding.
    window = group.sliding_window_size_in_chunks
    assert window is not None
    tail = range(max(0, end - window), end)
    # A resume needs the whole window, including any pages below the cursor.
    if not all(state.block_ids[i] for i in tail):
        return None
    return tail


def final_swa_tail_start_chunk(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    config_group_idx: int,
    decode_alignment_chunks: int | None = None,
) -> int | None:
    """The lowest chunk that a finish-time store of the final SWA tail can read.

    With sparse retention the cursor can pass the decode window before
    the request finishes. With dense retention the current segment start
    bounds the final partial segment because the committed prefix grows.

    Args:
        config: the scheduler offloading config.
        req_status: the request.
        config_group_idx: the index of the group in the offloading config.
        decode_alignment_chunks: precomputed alignment for decode windows.

    Returns:
        The first chunk of the final tail, or None if the group has no final
        SWA tail.

    """
    group_config = config.kv_group_configs[config_group_idx]
    if config.retention_interval == 0:
        if req_status.req.status is not RequestStatus.RUNNING:
            tail = _decode_window(config, req_status, config_group_idx)
            return tail.start if tail is not None else None
        if decode_alignment_chunks is None:
            decode_alignment_chunks = decode_alignment(config, group_config)
        if decode_alignment_chunks is None or req_status.req.resumable:
            return None
        # The reuse scan only needs a lower bound. Check page availability
        # when the request finishes.
        end = _decode_window_end(req_status, config_group_idx, decode_alignment_chunks)
        if end <= 0:
            return None
        window = group_config.sliding_window_size_in_chunks
        assert window is not None
        return max(0, end - window)
    if config.retention_interval is not None:
        return None
    alignment_blocks = _final_swa_alignment_blocks(config, group_config)
    if alignment_blocks is None:
        return None
    num_chunks = req_status.storable_chunks(
        group_config,
        req_status.group_states[config_group_idx],
        req_status.num_offloadable_tokens(_committed_num_tokens(req_status.req)),
    )
    return _segment_start_chunk(config.blocks_per_chunk, alignment_blocks, num_chunks)


def _committed_num_tokens(req: Request) -> int:
    """The tokens of a finished request that the GPU prefix cache commits.

    For a running request, this is a lower bound of the value at finish.
    """
    # The final sampled token's slot is never committed (under spec decode it
    # holds a rejected draft's KV), so a block ending there must not be
    # stored. A request that finished before its prefill completed (e.g. an
    # error) has computed only num_computed_tokens of its prompt.
    return min(req.num_computed_tokens, max(req.num_prompt_tokens, req.num_tokens - 1))


def _segment_start_chunk(
    blocks_per_chunk: int, alignment_blocks: int, num_chunks: int
) -> int:
    """The first chunk of the aligned segment that holds chunk num_chunks."""
    num_blocks = num_chunks * blocks_per_chunk
    return (num_blocks - num_blocks % alignment_blocks) // blocks_per_chunk


def _final_swa_alignment_blocks(
    config: SchedulerOffloadConfig, group_config: GroupOffloadConfig
) -> int | None:
    """Return representable final-tail alignment for a SWA group."""
    alignment_tokens = config.alignment_tokens
    if (
        alignment_tokens is None
        or not issubclass(group_config.manager_cls, SlidingWindowManager)
        or alignment_tokens % group_config.tokens_per_block != 0
    ):
        return None
    return alignment_tokens // group_config.tokens_per_block
