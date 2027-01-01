# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    CachedBlockIds,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.base import (  # noqa: E501
    StoreJobSink,
)
from vllm.utils.math_utils import round_down
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.request import RequestStatus


def _last_decode_boundary(
    config: SchedulerOffloadConfig, req_status: RequestOffloadState, num_tokens: int
) -> int | None:
    boundary = round_down(num_tokens, config.scheduler_block_size)
    max_boundary = req_status.num_offloadable_tokens(num_tokens)
    if req_status.req.num_prompt_tokens < boundary <= max_boundary:
        return boundary
    return None


def collect_finished_decode_states(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    block_ids: tuple[list[int], ...],
    cached_block_ids: CachedBlockIds,
) -> list[tuple[int, int, int]]:
    """Select the last decode states, using Core's cache after preemption."""
    request = req_status.req
    if request.resumable or request.status not in (
        RequestStatus.FINISHED_STOPPED,
        RequestStatus.FINISHED_LENGTH_CAPPED,
        RequestStatus.FINISHED_REPETITION,
    ):
        return []

    # Same processed-token basis as Core's `cache_blocks_on_free`: tokens that
    # are still in flight have no finalized state yet.
    confirmed_tokens = max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    )
    if request.num_preemptions:
        # Core caches valid resume states before calling request_finished.
        # Recomputed mid-block prefill inputs are not eligible sources.
        return resolve_cached_decode_states(
            config, req_status, cached_block_ids, confirmed_tokens
        )
    boundary = _last_decode_boundary(config, req_status, confirmed_tokens)
    if boundary is None:
        return []

    states = []
    for group in config.kv_group_configs:
        if not group.requires_cow_source or group.group_idx >= len(block_ids):
            continue
        if boundary % group.tokens_per_block:
            continue
        group_blocks = block_ids[group.group_idx]
        block_idx = boundary // group.tokens_per_block - 1
        if block_idx < len(group_blocks) and (block_id := group_blocks[block_idx]):
            states.append((group.group_idx, block_id, boundary))
    return states


def _cached_states_at(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    cached_block_ids: CachedBlockIds,
    boundary: int,
) -> list[tuple[int, int, int]]:
    group_ids = [
        group.group_idx
        for group in config.kv_group_configs
        if group.requires_cow_source
    ]
    block_hash = req_status.req.block_hashes[boundary // config.tokens_per_hash - 1]
    block_ids = cached_block_ids(block_hash, group_ids) or ()
    return [
        (group_idx, block_id, boundary)
        for group_idx, block_id in zip(group_ids, block_ids)
    ]


def resolve_cached_decode_states(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    cached_block_ids: CachedBlockIds,
    num_offloadable: int,
) -> list[tuple[int, int, int]]:
    """Select the recurrent block states that Core caches at the last
    common-grid decode boundary within `num_offloadable` tokens."""
    boundary = _last_decode_boundary(config, req_status, num_offloadable)
    if boundary is None:
        return []
    return _cached_states_at(config, req_status, cached_block_ids, boundary)


def resolve_last_cached_states(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    cached_block_ids: CachedBlockIds,
    num_offloadable: int,
) -> list[tuple[int, int, int]]:
    """Select the recurrent block states at the last common-grid boundary within
    `num_offloadable` tokens that Core still caches, in the output or the prompt."""
    step = config.scheduler_block_size
    for boundary in range(round_down(num_offloadable, step), 0, -step):
        if states := _cached_states_at(config, req_status, cached_block_ids, boundary):
            return states
    return []


def build_aligned_boundary_store_jobs(
    config: SchedulerOffloadConfig,
    events_tracker: OffloadingEventsTracker,
    boundaries: Mapping[ReqId, list[tuple[int, int, int]]],
    req_states: Mapping[ReqId, RequestOffloadState],
    sink: StoreJobSink,
    *,
    finished_source: bool = False,
) -> None:
    """Build store jobs for recurrent states at aligned token boundaries."""
    num_groups = len(config.kv_group_configs)
    config_group_idx_by_group = {
        group.group_idx: config_group_idx
        for config_group_idx, group in enumerate(config.kv_group_configs)
    }
    for req_id, entries in boundaries.items():
        req_status = req_states.get(req_id)
        if req_status is None:
            continue
        req = req_status.req
        max_boundary = req_status.num_offloadable_tokens(req.num_tokens)
        for group_idx, block_id, boundary in entries:
            config_group_idx = config_group_idx_by_group.get(group_idx)
            if config_group_idx is None:
                continue
            group_config = config.kv_group_configs[config_group_idx]
            if (
                block_id == 0
                or boundary > max_boundary
                or boundary % group_config.tokens_per_chunk != 0
            ):
                continue

            key = req_status.boundary_key(group_idx, boundary)
            store_output = sink.prepare_store(
                [key], [boundary], req_status.make_req_context()
            )
            if store_output is None or store_output.keys_to_retry:
                # A boundary source is offered once, including a handoff the
                # manager cannot place and a finished decode checkpoint.
                sink.record_allocation_failure()
                if store_output is None:
                    continue
            if not store_output.keys_to_store:
                continue

            group_sizes = [0] * num_groups
            group_sizes[config_group_idx] = 1
            block_indices = [0] * num_groups
            block_indices[config_group_idx] = (
                boundary // group_config.tokens_per_block - 1
            )
            sink.add_job(
                req_id,
                {key: boundary},
                GPULoadStoreSpec(
                    [block_id],
                    group_sizes=group_sizes,
                    block_indices=block_indices,
                ),
                store_output.store_spec,
                # A finished source already has its bytes and may be reused
                # this step. A handoff can be produced by this step's CoW.
                fenced_block_ids=None if finished_source else [block_id],
                deferred_fence_block_ids=[block_id] if finished_source else None,
            )
            events_tracker.record_store(
                req,
                group_config,
                boundary // group_config.tokens_per_chunk - 1,
                key,
            )
