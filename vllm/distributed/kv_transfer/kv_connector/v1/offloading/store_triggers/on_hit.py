# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (  # noqa: E501
    StoreJobSink,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (  # noqa: E501
    OnComputeStoreHandler,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import StoreTrigger


class OnHitStoreHandler(OnComputeStoreHandler):
    """Offers the chunks each group's hit reads: the whole prefix for full
    attention, the last window for a sliding window. Declined chunks are retried
    and drained as computed ones are."""

    trigger = StoreTrigger.ON_HIT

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
            next_idxs.append(0 if window is None else max(0, end - window))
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
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        hits = {req_id: req_states[req_id] for req_id in self._hits}
        super().build_store_jobs(scheduler_output, hits, sink)
