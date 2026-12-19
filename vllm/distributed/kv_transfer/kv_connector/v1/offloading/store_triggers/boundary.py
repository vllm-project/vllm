# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (  # noqa: E501
    StoreJobSink,
)
from vllm.utils.math_utils import round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.request import RequestStatus


def collect_finished_decode_states(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    block_ids: tuple[list[int], ...],
) -> list[tuple[int, int, int]]:
    """Select recurrent block states at the last common-grid decode boundary."""
    request = req_status.req
    if (
        request.num_preemptions
        or request.resumable
        or request.status
        not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )
    ):
        return []

    # Same processed-token basis as Core's `cache_blocks_on_free`: tokens that
    # are still in flight have no finalized state yet.
    confirmed_tokens = max(
        0, request.num_computed_tokens - request.num_in_flight_tokens
    )
    max_boundary = req_status.num_offloadable_tokens(confirmed_tokens)
    common_boundary = round_down(confirmed_tokens, config.scheduler_block_size)

    states = []
    for group in config.kv_group_configs:
        if not group.requires_cow_source or group.group_idx >= len(block_ids):
            continue
        boundary = common_boundary
        if boundary % group.tokens_per_block:
            continue
        if not request.num_prompt_tokens < boundary <= max_boundary:
            continue
        group_blocks = block_ids[group.group_idx]
        block_idx = boundary // group.tokens_per_block - 1
        if block_idx < len(group_blocks) and (block_id := group_blocks[block_idx]):
            states.append((group.group_idx, block_id, boundary))
    return states


def resolve_cached_decode_states(
    config: SchedulerOffloadConfig,
    req_status: RequestOffloadState,
    block_pool: BlockPool,
    num_offloadable: int,
) -> list[tuple[int, int, int]]:
    """Select the recurrent block states that Core caches at the last
    common-grid decode boundary within `num_offloadable` tokens."""
    request = req_status.req
    boundary = round_down(num_offloadable, config.scheduler_block_size)
    if boundary <= request.num_prompt_tokens:
        return []
    group_ids = []
    for group, state in zip(config.kv_group_configs, req_status.group_states):
        if not group.requires_cow_source:
            continue
        required_chunks = boundary // group.tokens_per_chunk
        if req_status.storable_chunks(group, state, boundary) < required_chunks:
            return []
        group_ids.append(group.group_idx)
    block_hash = request.block_hashes[boundary // config.tokens_per_hash - 1]
    blocks = block_pool.get_cached_block(block_hash, group_ids)
    if not blocks or any(block_pool.is_block_unmaterialized(b) for b in blocks):
        return []
    return [
        (group_idx, block.block_id, boundary)
        for group_idx, block in zip(group_ids, blocks)
    ]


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

            key = req_status.register_boundary_key(group_idx, boundary)
            store_output = sink.prepare_store([key], req_status.make_req_context())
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
                [key],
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
