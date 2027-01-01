# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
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
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.boundary import (  # noqa: E501
    build_aligned_boundary_store_jobs,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.kv_offload.base import GPULoadStoreSpec, OffloadKey, StoreTrigger


class OnHandoffStoreHandler(StoreTriggerHandler):
    """Stores the state blocks that the KV cache manager hands off
    (StoreTrigger.ON_HANDOFF).

    The hand-off arrives when a recurrent state block is about to be reused.
    Its source is short-lived, so every store mode stores it at the same step.
    """

    trigger = StoreTrigger.ON_HANDOFF

    def __init__(
        self,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
    ):
        super().__init__(config, events_tracker)
        self._cow_source_groups = frozenset(
            group_config.group_idx
            for group_config in config.kv_group_configs
            if group_config.requires_cow_source
        )

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        # The aligned boundary and CoW sources come from the scheduler output.
        # The partial tail also reads the request's block ids of full-attention
        # groups, which are never zeroed, and of attention windows.
        group = self._config.kv_group_configs[config_group_idx]
        if not self._config.supports_partial_tail or not group.reaches_from_request_end:
            return None
        boundary = self._partial_tail_boundary(req_status)
        return group.load_start_chunk(boundary, boundary + 1)

    def _partial_tail_boundary(self, req_status: RequestOffloadState) -> int:
        cache_hit_alignment = self._config.cache_hit_alignment_tokens
        assert cache_hit_alignment is not None
        return get_reusable_prefix_length(
            req_status.req.num_prompt_tokens,
            num_hash_lookahead_tokens=self._config.num_hash_lookahead_tokens,
            alignment_tokens=cache_hit_alignment,
        )

    @override
    def needs_write_candidates(self, scheduler_output: SchedulerOutput) -> bool:
        block_state = scheduler_output.kv_connector_block_state
        return bool(block_state and block_state.boundary_state_offloads)

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        block_state = scheduler_output.kv_connector_block_state
        handoffs = block_state.boundary_state_offloads if block_state else None
        if not handoffs:
            return
        self._build_aligned_boundary_store_jobs(handoffs, req_states, sink)
        if self._config.supports_partial_tail:
            self._build_partial_tail_store_jobs(handoffs, req_states, sink)

    def _build_aligned_boundary_store_jobs(
        self,
        handoffs: dict[str, list[tuple[int, int, int]]],
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        build_aligned_boundary_store_jobs(
            self._config, self._events_tracker, handoffs, req_states, sink
        )

    def _build_partial_tail_store_jobs(
        self,
        handoffs: dict[str, list[tuple[int, int, int]]],
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        partial_tail_block_size = self._config.partial_tail_block_size
        for req_id, entries in handoffs.items():
            entries = [
                entry for entry in entries if entry[2] % partial_tail_block_size != 0
            ]
            if not entries:
                continue
            req_status = req_states.get(req_id)
            assert req_status is not None
            req = req_status.req
            boundary = self._partial_tail_boundary(req_status)
            entries = [entry for entry in entries if entry[2] == boundary]
            if not entries:
                continue
            group_states = {
                group.group_idx: state
                for group, state in zip(
                    self._config.kv_group_configs, req_status.group_states
                )
            }
            max_boundary = min(
                req.num_prompt_tokens,
                req_status.max_offload_tokens or req.num_prompt_tokens,
            )
            assert boundary > 0
            assert boundary % self._config.tokens_per_hash == 0
            assert boundary <= max_boundary

            cow_blocks = {group_idx: block_id for group_idx, block_id, _ in entries}
            assert self._cow_source_groups.issubset(cow_blocks)

            assert boundary % partial_tail_block_size != 0
            group_block_idx = [
                (boundary - 1) // group.tokens_per_block
                for group in self._config.kv_group_configs
            ]
            if any(
                group.group_idx not in self._cow_source_groups
                and group_block_idx[config_group_idx]
                >= len(group_states[group.group_idx].block_ids)
                for config_group_idx, group in enumerate(self._config.kv_group_configs)
            ):
                continue
            # Key -> (config group index, end token, source block). The shortest
            # request that can hit the boundary has one more token, and reads
            # the most of a window.
            sources: dict[OffloadKey, tuple[int, int, int]] = {}
            for config_group_idx, group in enumerate(self._config.kv_group_configs):
                group_state = group_states[group.group_idx]
                block_ids = group_state.block_ids
                for chunk_end in group.partial_tail_chunk_ends(boundary, boundary + 1):
                    chunk_idx = (chunk_end - 1) // group.tokens_per_chunk
                    if chunk_idx < group_state.num_unwritten_chunks:
                        continue
                    key = req_status.register_boundary_key(group, chunk_end)
                    block_id = (
                        cow_blocks[group.group_idx]
                        if group.group_idx in self._cow_source_groups
                        else block_ids[(chunk_end - 1) // group.tokens_per_block]
                    )
                    sources[key] = (config_group_idx, chunk_end, block_id)
            if any(block_id == 0 for _, _, block_id in sources.values()):
                # The scheduler zeroed a source block after it was reused.
                continue

            store_output = sink.prepare_store(
                list(sources),
                [chunk_end for _, chunk_end, _ in sources.values()],
                req_status.make_req_context(),
            )
            if store_output is None:
                # A hand-off is not offered again.
                sink.record_allocation_failure()
                continue
            if store_output.keys_to_retry:
                # A hand-off is not offered again.
                sink.record_allocation_failure()
            if not store_output.keys_to_store:
                continue

            keys_to_store = set(store_output.keys_to_store)
            stored = {key: src for key, src in sources.items() if key in keys_to_store}
            group_sizes = [0] * len(self._config.kv_group_configs)
            block_indices = [0] * len(self._config.kv_group_configs)
            for key, (config_group_idx, chunk_end, _) in stored.items():
                group = self._config.kv_group_configs[config_group_idx]
                block_idx = (chunk_end - 1) // group.tokens_per_block
                if (
                    group.reaches_from_request_end
                    and chunk_end % group.tokens_per_chunk == 0
                ):
                    self._events_tracker.record_store(req, group, block_idx, key)
                else:
                    self._events_tracker.record_partial_store(
                        req, group, chunk_end, key
                    )
                if group_sizes[config_group_idx] == 0:
                    block_indices[config_group_idx] = block_idx
                group_sizes[config_group_idx] += 1
            source_blocks = [block_id for _, _, block_id in stored.values()]

            sink.add_job(
                req_id,
                {key: chunk_end for key, (_, chunk_end, _) in stored.items()},
                GPULoadStoreSpec(
                    source_blocks,
                    group_sizes=group_sizes,
                    block_indices=block_indices,
                ),
                store_output.store_spec,
                fenced_block_ids=source_blocks,
            )
