# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator, Mapping

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import ReqId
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
    resolve_cached_decode_states,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.candidates import (  # noqa: E501
    KeyChunk,
    add_store_job,
    iter_store_chunks,
    store_boundaries,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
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
    def pending_store_block_ids(
        self, req_states: Mapping[ReqId, RequestOffloadState]
    ) -> Iterator[int]:
        """A cache reset can preempt a request before the next allocation."""
        for req_id in self._last_computed_tokens:
            state = req_states[req_id]
            # Preemption resets progress. An intervening abort changes the
            # status but leaves the spill pending until build_store_jobs.
            req = state.req
            if (
                req.num_preemptions > 0
                and req.num_computed_tokens == 0
                and not state.transfer_jobs
            ):
                for group in state.group_states:
                    yield from group.block_ids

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
            if req_status is None:
                continue
            if req_status.transfer_jobs:
                logger.debug(
                    "Request %s: skipping preemption spill while %d "
                    "transfer job(s) are in flight",
                    req_id,
                    len(req_status.transfer_jobs),
                )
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
            if req_id in finished or (
                req_id in preempted and req_id not in new_req_ids
            ):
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
        req_id = req_status.req.request_id
        num_offloadable = req_status.num_offloadable_tokens(computed_tokens)
        if self._config.supports_handoff:
            # Attention KV is reusable only up to a recurrent state, so spill
            # up to the latest one that Core still caches.
            states = resolve_cached_decode_states(
                self._config, req_status, sink.get_cached_block_ids, num_offloadable
            )
            if not states:
                return
            num_offloadable = states[0][2]
            build_aligned_boundary_store_jobs(
                self._config,
                self._events_tracker,
                {req_id: states},
                {req_id: req_status},
                sink,
            )

        boundaries = store_boundaries(
            self._config, req_status.req, resume_tokens=num_offloadable
        )
        candidate_keys: list[OffloadKey] = []
        positions: list[int] = []
        key_chunks: list[KeyChunk] = []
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
            window = group_config.load_window_size_in_chunks(num_offloadable)
            start_chunk = 0 if window is None else max(0, num_chunks - window)
            for chunk_idx in iter_store_chunks(
                self._config,
                group_config,
                group_state,
                start_chunk,
                num_chunks,
                final_segment_end_chunk_idx=(
                    num_chunks if self._config.retention_interval is None else None
                ),
                reachable_boundaries=boundaries,
            ):
                candidate_keys.append(group_state.offload_keys[chunk_idx])
                positions.append((chunk_idx + 1) * group_config.tokens_per_chunk)
                key_chunks.append(KeyChunk(group_idx, chunk_idx))

        if not candidate_keys:
            return

        store_output = sink.prepare_store(
            candidate_keys,
            positions,
            req_status.make_req_context(),
        )
        if store_output is None:
            logger.debug("Request %s: preemption store declined", req_id)
            sink.record_allocation_failure()
            return
        if store_output.keys_to_retry:
            # A preemption spill is not offered again.
            sink.record_allocation_failure()
        if not store_output.keys_to_store:
            return

        add_store_job(
            self._config,
            self._events_tracker,
            req_status,
            candidate_keys,
            positions,
            key_chunks,
            store_output,
            sink,
            write_candidate_block_ids=sink.write_candidate_block_ids,
        )
