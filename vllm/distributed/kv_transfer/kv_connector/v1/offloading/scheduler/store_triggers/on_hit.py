# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterator, Mapping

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
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.candidates import (  # noqa: E501
    select_store_candidates,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.on_compute import (  # noqa: E501
    OnComputeStoreHandler,
    _OfferResult,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import StoreTrigger


class OnHitStoreHandler(OnComputeStoreHandler):
    """Offers the chunks each group's hit reads: the whole prefix for full
    attention, the last window for a sliding window. Declined chunks are retried
    and drained as computed ones are."""

    trigger = StoreTrigger.ON_HIT

    def __init__(
        self, config: SchedulerOffloadConfig, events_tracker: OffloadingEventsTracker
    ):
        super().__init__(config, events_tracker)
        self._hits: dict[ReqId, int] = {}

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._hits.pop(req_id, None)
        super().on_request_removed(req_id)

    @override
    def reset(self) -> None:
        self._hits.clear()
        self._next_stored_chunk_idxs.clear()
        super().reset()

    @override
    def on_request_admitted(
        self, req_status: RequestOffloadState, num_hit_tokens: int
    ) -> None:
        if num_hit_tokens == 0:
            return
        next_idxs = []
        for group_config in self._config.kv_group_configs:
            window = group_config.load_window_size_in_chunks(num_hit_tokens)
            end = cdiv(num_hit_tokens, group_config.tokens_per_chunk)
            start = 0 if window is None else max(0, end - window)
            anchor = group_config.cache_hit_first_chunk(req_status.req.num_tokens)
            next_idxs.append(start if anchor is None else max(start, anchor))
        req_id = req_status.req.request_id
        self._hits[req_id] = num_hit_tokens
        self._next_stored_chunk_idxs[req_id] = next_idxs

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        self.on_request_removed(req_id)

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        req_id = req_status.req.request_id
        if req_id not in self._hits:
            return None
        return self._next_stored_chunk_idxs[req_id][config_group_idx]

    @override
    def pending_store_block_ids(
        self, req_states: Mapping[ReqId, RequestOffloadState]
    ) -> Iterator[int]:
        for req_id, hit_tokens in self._hits.items():
            state = req_states[req_id]
            if state.finished_context is not None and not state.finished_signaled:
                yield from self._pending_chunk_block_ids(
                    state, min(hit_tokens, state.req.num_computed_tokens)
                )

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        if self._hits:
            self._build_chunk_jobs(
                scheduler_output, req_states, sink, eligible=self._hits
            )

    @override
    def _offer(
        self,
        req_status: RequestOffloadState,
        scheduler_output: SchedulerOutput,
        sink: StoreJobSink,
        *,
        drain: bool,
    ) -> _OfferResult:
        req_id = req_status.req.request_id
        next_idxs = self._next_stored_chunk_idxs[req_id]
        candidates = select_store_candidates(
            self._config,
            scheduler_output,
            req_status,
            next_idxs,
            num_hit_tokens=self._hits[req_id],
        )
        result = self._store_candidates(
            req_status, next_idxs, candidates, sink, drain=drain
        )
        if result.done:
            self._hits.pop(req_id)
        return result
