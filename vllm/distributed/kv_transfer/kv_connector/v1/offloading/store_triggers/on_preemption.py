# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from typing_extensions import override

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
    StoreTriggerHandler,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadKey,
    StoreTrigger,
)

logger = init_logger(__name__)


class OnPreemptionStoreHandler(StoreTriggerHandler):
    """Spills a request's computed KV chunks only on preemption
    (StoreTrigger.ON_PREEMPTION)."""

    trigger = StoreTrigger.ON_PREEMPTION

    def __init__(
        self,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
    ):
        super().__init__(config, events_tracker)
        # req_id -> last known total computed tokens before preemption resets it.
        self._last_computed_tokens: dict[ReqId, int] = {}

    @override
    def on_load_scheduled(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
    ) -> None:
        req_id = req_status.req.request_id
        self._last_computed_tokens[req_id] = max(
            self._last_computed_tokens.get(req_id, 0),
            num_cached_tokens,
        )

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._last_computed_tokens.pop(req_id, None)

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        self._last_computed_tokens.pop(req_id, None)

    @override
    def reset(self) -> None:
        self._last_computed_tokens.clear()

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        return 0

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        preempted = scheduler_output.preempted_req_ids or ()
        new_req_ids = {req.req_id for req in scheduler_output.scheduled_new_reqs}
        finished = scheduler_output.finished_req_ids or ()

        for req_id in preempted:
            computed_tokens = self._last_computed_tokens.pop(req_id, 0)
            if req_id in new_req_ids:
                # Cache-reset same-step reload; GPU blocks are already replaced.
                continue
            req_status = req_states.get(req_id)
            if req_status is None or req_status.transfer_jobs:
                continue
            # Bound to the committed KV horizon so rejected speculative drafts
            # or unconfirmed sampled slots are never stored.
            req = req_status.req
            committed_cap = max(req.num_prompt_tokens, req.num_tokens - 1)
            committed_tokens = min(computed_tokens, committed_cap)
            if committed_tokens <= 0:
                continue
            self._offer_preempted(req_status, committed_tokens, sink)

        for req_id, num_sched in scheduler_output.num_scheduled_tokens.items():
            if req_id in finished or req_id in preempted:
                continue
            req_status = req_states.get(req_id)
            if req_status is None:
                continue
            self._last_computed_tokens[req_id] = (
                req_status.req.num_computed_tokens + num_sched
            )

    def _offer_preempted(
        self,
        req_status: RequestOffloadState,
        computed_tokens: int,
        sink: StoreJobSink,
    ) -> None:
        req = req_status.req
        req_id = req.request_id
        blocks_per_chunk = self._config.blocks_per_chunk
        num_offloadable = req_status.num_offloadable_tokens(computed_tokens)

        candidate_keys: list[OffloadKey] = []
        key_chunks: list[tuple[int, int]] = []
        for group_idx, (group_config, group_state) in enumerate(
            zip(self._config.kv_group_configs, req_status.group_states)
        ):
            if group_config.requires_cow_source:
                continue
            num_chunks = req_status.storable_chunks(
                group_config, group_state, num_offloadable
            )
            if num_chunks <= 0:
                continue
            start_chunk = 0
            window = group_config.load_window_size_in_chunks(num_offloadable)
            if window is not None:
                start_chunk = max(0, num_chunks - window)
            block_ids = group_state.block_ids
            offload_keys = group_state.offload_keys
            for chunk_idx in range(start_chunk, num_chunks):
                blk_start = chunk_idx * blocks_per_chunk
                blk_end = blk_start + blocks_per_chunk
                if blk_end > len(block_ids):
                    break
                if 0 in block_ids[blk_start:blk_end]:
                    continue
                candidate_keys.append(offload_keys[chunk_idx])
                key_chunks.append((group_idx, chunk_idx))

        if not candidate_keys:
            return

        store_output = sink.prepare_store(candidate_keys, req_status.make_req_context())
        if store_output is None:
            logger.debug("Request %s: preemption store declined", req_id)
            sink.record_allocation_failure()
            return
        if store_output.keys_to_retry:
            # A preemption spill is not offered again.
            sink.record_allocation_failure()
        if not store_output.keys_to_store:
            return

        ordered_keys = tuple(dict.fromkeys(store_output.keys_to_store))
        keys_to_store = set(ordered_keys)
        store_chunks: list[list[tuple[int, OffloadKey]]] = [
            [] for _ in self._config.kv_group_configs
        ]
        for key, (group_idx, chunk_idx) in zip(candidate_keys, key_chunks, strict=True):
            if key in keys_to_store:
                store_chunks[group_idx].append((chunk_idx, key))

        group_sizes: list[int] = []
        block_indices: list[int] = []
        src_block_ids: list[int] = []
        fenced_block_ids: list[int] = []
        for group_config, group_state, chunks in zip(
            self._config.kv_group_configs,
            req_status.group_states,
            store_chunks,
        ):
            block_ids = group_state.block_ids
            num_group_blocks = 0
            start_gpu_block_idx: int | None = None
            for chunk_idx, offload_key in chunks:
                self._events_tracker.record_store(
                    req, group_config, chunk_idx, offload_key
                )
                gpu_block_idx = chunk_idx * blocks_per_chunk
                if start_gpu_block_idx is None:
                    start_gpu_block_idx = gpu_block_idx
                for i in range(blocks_per_chunk):
                    bid = block_ids[gpu_block_idx + i]
                    src_block_ids.append(bid)
                    num_group_blocks += 1
                    fenced_block_ids.append(bid)
            group_sizes.append(num_group_blocks)
            block_indices.append(start_gpu_block_idx or 0)

        sink.add_job(
            req_id,
            ordered_keys,
            GPULoadStoreSpec(
                src_block_ids,
                group_sizes=group_sizes,
                block_indices=block_indices,
            ),
            store_output.store_spec,
            fenced_block_ids=fenced_block_ids or None,
        )
