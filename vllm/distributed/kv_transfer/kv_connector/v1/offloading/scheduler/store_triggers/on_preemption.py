# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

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
    window_is_masked,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    OffloadKey,
    StoreTrigger,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


def _committed_tokens(req: Request, computed_tokens: int) -> int:
    """Leave out rejected speculative drafts and unconfirmed sampled slots."""
    return min(computed_tokens, max(req.num_prompt_tokens, req.num_tokens - 1))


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
        req = req_status.req
        if req.is_finished() or req.status is RequestStatus.PREEMPTED:
            # A preempted request gets new blocks before the next spill.
            return None
        if self._config.supports_handoff:
            # The spill ends at a recurrent state, which can be much earlier.
            return 0
        num_tokens = req_status.num_offloadable_tokens(
            _committed_tokens(req, req.num_computed_tokens)
        )
        storable_chunks = self._storable_chunks(req_status, num_tokens)
        if not storable_chunks:
            return 0
        window_anchor = self._window_anchor(storable_chunks)
        if (alignment := self._config.alignment_tokens) is not None:
            window_anchor = round_down(window_anchor, alignment)
        start_chunk = self._config.kv_group_configs[config_group_idx].load_start_chunk(
            window_anchor, req.num_tokens
        )
        # The tokens only grow until the spill, but its window can start up to
        # two chunks earlier when it does not end at a chunk boundary.
        return max(0, start_chunk - 2)

    def _storable_chunks(
        self, req_status: RequestOffloadState, num_offloadable: int
    ) -> list[tuple[int, int]]:
        """The groups a spill reads, with their number of storable chunks."""
        groups = self._config.kv_group_configs
        return [
            (i, count)
            for i, (group, state) in enumerate(zip(groups, req_status.group_states))
            if not group.requires_cow_source
            and (count := req_status.storable_chunks(group, state, num_offloadable)) > 0
        ]

    def _window_anchor(self, storable_chunks: list[tuple[int, int]]) -> int:
        """The last position up to which all of these groups have chunks."""
        groups = self._config.kv_group_configs
        return min(count * groups[i].tokens_per_chunk for i, count in storable_chunks)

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
            committed_tokens = _committed_tokens(req_status.req, computed_tokens)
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

        groups = self._config.kv_group_configs
        storable_chunks = self._storable_chunks(req_status, num_offloadable)
        if not storable_chunks:
            return
        window_anchor = self._window_anchor(storable_chunks)
        boundaries = store_boundaries(
            self._config, req_status.req, resume_tokens=num_offloadable
        )
        if self._config.retention_interval is not None:
            # Only sparse retention needs this explicit resume point mid-prefill.
            boundaries += (window_anchor,)

        # Fall back to an aligned tail, if any, only when a group masks the
        # unaligned window. Otherwise older chunks can crowd out the hit at
        # capacity.
        num_tokens = req_status.req.num_tokens
        alignment = self._config.alignment_tokens
        if alignment is not None and window_anchor % alignment:
            for i, count in storable_chunks:
                if window_is_masked(
                    self._config,
                    groups[i],
                    window_anchor,
                    num_tokens,
                    count,
                    boundaries,
                ):
                    window_anchor = round_down(window_anchor, alignment)
                    break

        candidate_keys: list[OffloadKey] = []
        positions: list[int] = []
        key_chunks: list[KeyChunk] = []
        for group_idx, num_chunks in storable_chunks:
            group_config = groups[group_idx]
            group_state = req_status.group_states[group_idx]
            tokens_per_chunk = group_config.tokens_per_chunk
            # Spill as many chunks as a hit at the last computed token reads. A
            # partial chunk is not stored, so they start earlier, which a resend
            # of the prompt needs. Also cover the shared resume window; later
            # spills can complete reachable windows past it.
            window = cdiv(
                num_offloadable, tokens_per_chunk
            ) - group_config.load_start_chunk(num_offloadable, num_tokens)
            start_chunk = min(
                max(0, num_chunks - window),
                # The attention chunk that the last stored chunk ends in.
                group_config.load_start_chunk(
                    num_chunks * tokens_per_chunk, num_tokens
                ),
            )
            anchor_start = group_config.load_start_chunk(window_anchor, num_tokens)
            if anchor_start < cdiv(window_anchor, tokens_per_chunk):
                start_chunk = min(start_chunk, anchor_start)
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
